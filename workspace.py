"""Workspace widgets and local non-destructive edit storage."""
import json
import os
from pathlib import Path
import numpy as np
import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter,QColor,QPen,QPolygonF
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QWidget
import engine

IMAGE_EXTS={'.cr3','.cr2','.raf','.dng','.nef','.arw','.jpg','.jpeg','.png','.tif','.tiff'}

class Session:
    def __init__(self,path=None):
        self.path=Path(path) if path else Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'TakaLab'/'edits.json'
        self.data={}
        if self.path.exists():
            try:
                self.data=json.loads(self.path.read_text(encoding='utf-8'))
                if not isinstance(self.data,dict):raise ValueError('Invalid edit store')
            except (ValueError,OSError):
                self.path=self.path.with_name('edits-recovery.json')
                if self.path.exists():raise RuntimeError('Edit store requires recovery')
    def get(self,p):
        return {**engine.DEFAULTS,**self.data.get(str(Path(p).resolve()),{})}
    def put(self,p,params):
        self.data[str(Path(p).resolve())]=dict(params)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp=self.path.with_suffix('.tmp')
        temp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2),encoding='utf-8')
        temp.replace(self.path)

def histogram_data(a):
    rgb=np.stack([np.histogram(a[:,:,i],bins=256,range=(0,1))[0] for i in range(3)])
    light=cv2.cvtColor(a.astype(np.float32),cv2.COLOR_RGB2LAB)[:,:,0]
    return rgb,np.histogram(light,bins=256,range=(0,100))[0]

class Histogram(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(115)
        self.setMaximumHeight(150)
        self.mode='RGB'
        self.logarithmic=False
        self.data=None
    def set_mode(self,mode):
        self.mode=mode
        self.update()
    def set_scale(self,scale):
        self.logarithmic=scale=='Log';self.update()
    def set_image(self,a):
        self.data=histogram_data(a)
        self.update()
    def paintEvent(self,event):
        p=QPainter(self)
        p.fillRect(self.rect(),QColor('#18191b'))
        w,h=self.width()-12,self.height()-20
        for i in range(5):
            x=6+w*i/4
            p.setPen(QColor('#414246'))
            p.drawLine(QPointF(x,4),QPointF(x,h))
        if self.data is not None:
            rows=self.data[0] if self.mode=='RGB' else self.data[1][None,:]
            colors=['#ed6b70','#6dc791','#6999ee'] if self.mode=='RGB' else ['#c4c4c4']
            if self.logarithmic:rows=np.log1p(rows)
            peak=max(1.,float(rows.max()))
            for row,color in zip(rows,colors):
                points=QPolygonF([QPointF(6+i*w/255,h-(h-5)*float(y)/peak) for i,y in enumerate(row)])
                p.setPen(QPen(QColor(color),1.2))
                p.drawPolyline(points)
        p.setPen(QColor('#aaaaaa'))
        p.drawText(6,self.height()-4,'0')
        p.drawText(self.width()-30,self.height()-4,'255' if self.mode=='RGB' else '100')

def thumbnail(path,size=256):
    from PIL import Image,ImageOps
    from io import BytesIO
    path=Path(path)
    if path.suffix.lower() in {'.cr3','.cr2','.raf','.dng','.nef','.arw'}:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            try:
                t=raw.extract_thumb()
                if t.format==rawpy.ThumbFormat.JPEG:
                    with Image.open(BytesIO(t.data)) as im:
                        im=ImageOps.exif_transpose(im).convert('RGB')
                        im.thumbnail((size,size))
                        return np.ascontiguousarray(np.asarray(im))
                if t.format==rawpy.ThumbFormat.BITMAP:
                    return engine.u8(engine.preview(t.data.astype(np.float32)/255,size))
            except (rawpy.LibRawNoThumbnailError,rawpy.LibRawUnsupportedThumbnailError):
                pass
        # Do not demosaic a full RAW just to populate the strip.
        raise ValueError('No embedded thumbnail')
    if path.suffix.lower() in {'.tif','.tiff'}:
        return engine.u8(engine.preview(engine.load_image(path),size))
    with Image.open(path) as im:
        im.draft('RGB',(size,size))
        im=ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((size,size))
        return np.ascontiguousarray(np.asarray(im))

class Distribution(QWidget):
    """Compact proportional bars; counts refer to the developed preview."""
    def __init__(self):
        super().__init__()
        self.tones=None
        self.colors=[]
        self.setMinimumHeight(142)
        self.setMaximumHeight(142)
        self.setToolTip('Shadows: L* < 25; Midtones: 25 ≤ L* < 75; Highlights: L* ≥ 75. Color areas are approximate Lab clusters, not exact pixel colors. Saliency: local contrast, not gaze. Space: edge cues, not depth. Flow: image gradient, not light source.')
    def clear(self):
        self.tones=None;self.colors=[];self.update()
    def set_mask(self,s,selected):
        light=s.light[selected]
        if not light.size:self.clear();return
        low=float(np.mean(light<.25));high=float(np.mean(light>=.75))
        self.tones=[(QColor('#353535'),low),(QColor('#909090'),max(0.,1-low-high)),(QColor('#eeeeee'),high)]
        # Sample actual selected pixels for local palette; never average across mask boundaries.
        x=np.ascontiguousarray(s.lab[selected],dtype=np.float32)
        if len(x)>30000:
            x=x[np.random.default_rng(42).choice(len(x),30000,replace=False)]
        k=min(6,len(x));cv2.setRNGSeed(42)
        _,_,centers=cv2.kmeans(x,k,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.1),1,cv2.KMEANS_PP_CENTERS)
        colors=engine.u8(cv2.cvtColor(centers.reshape(1,-1,3),cv2.COLOR_LAB2RGB))[0]
        pixels=s.lab[selected];best=np.full(len(pixels),np.inf,np.float32);groups=np.zeros(len(pixels),np.uint8)
        for i,c in enumerate(centers):
            d=np.sum((pixels-c)**2,axis=1);m=d<best;best[m]=d[m];groups[m]=i
        fractions=np.bincount(groups,minlength=k)/len(groups)
        self.colors=[(QColor(*map(int,colors[i])),float(fractions[i])) for i in np.argsort(-fractions)]
        self.update()
    def set_region(self,a):
        lab=cv2.cvtColor(np.ascontiguousarray(a,dtype=np.float32),cv2.COLOR_RGB2LAB)
        light=lab[:,:,0]/100.
        low=float(np.mean(light<.25));high=float(np.mean(light>=.75))
        self.tones=[(QColor('#353535'),low),(QColor('#909090'),max(0.,1-low-high)),(QColor('#eeeeee'),high)]
        self.colors=[(QColor(*c),f) for c,f in engine.palette(a,k=6)]
        self.update()
    def set_support(self,s):
        low=float(np.mean(s.light<.25))
        high=float(np.mean(s.light>=.75))
        self.tones=[(QColor('#353535'),low),(QColor('#909090'),max(0.,1-low-high)),(QColor('#eeeeee'),high)]
        self.colors=[(QColor(*map(int,s.colors[i])),float(s.fractions[i])) for i in np.argsort(-s.fractions)]
        self.update()
    def paintEvent(self,event):
        p=QPainter(self)
        fg=self.palette().color(self.foregroundRole())
        w=max(1,self.width()-8)
        def bar(y,values):
            x=4
            cumulative=0.
            for c,f in values:
                cumulative+=f
                end=4+round(w*min(1.,cumulative))
                p.fillRect(x,y,max(0,end-x),15,c)
                x=end
        p.setPen(fg)
        p.drawText(4,12,'TONAL DISTRIBUTION · L*')
        if self.tones is None:
            p.drawText(4,35,'No image')
            return
        bar(18,self.tones)
        labels=['Shadows','Midtones','Highlights']
        for i,((c,f),label) in enumerate(zip(self.tones,labels)):
            x=4+i*w//3
            p.setPen(fg)
            p.drawText(x,46,label)
            p.drawText(x,60,f'{f:.1%}')
        p.drawText(4,77,'COLOR DISTRIBUTION')
        bar(83,self.colors)
        for i,(c,f) in enumerate(self.colors):
            x=4+(i%2)*(w//2)
            y=101+(i//2)*13
            p.fillRect(x,y,10,10,c)
            p.setPen(fg)
            p.drawText(x+14,y+10,f'{c.name().upper()}  {f:.1%}')
