import numpy as np
import cv2
from pathlib import Path

RAW_MODES=('Neutral','Standard','Highlight Recovery')
RAW_EXTS={'.cr3','.cr2','.raf','.dng','.nef','.arw'}

def load_image(path,raw_mode='Neutral',raw_ev=0.):
    ext=Path(path).suffix.lower()
    if ext in RAW_EXTS:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            if raw_mode not in RAW_MODES:raise ValueError(raw_mode)
            # Explicit sRGB-like transfer, with LibRaw's legacy default gamma retained for Neutral.
            kw=dict(use_camera_wb=True,no_auto_bright=raw_mode!='Standard',output_bps=16,output_color=rawpy.ColorSpace.sRGB,gamma=(2.222,4.5),highlight_mode=rawpy.HighlightMode.Blend if raw_mode=='Highlight Recovery' else rawpy.HighlightMode.Clip)
            if raw_ev:
                if not -2<=raw_ev<=3:raise ValueError('RAW EV must be between -2 and +3')
                kw.update(exp_shift=2.**raw_ev,exp_preserve_highlights=1.)
            a=raw.postprocess(**kw)
        return a.astype(np.float32)/65535
    if ext in ('.tif','.tiff'):
        import tifffile
        a=tifffile.imread(path)
        if a.ndim==2: a=np.repeat(a[...,None],3,axis=2)
        if a.ndim!=3 or a.shape[2] not in (3,4): raise ValueError('RGB TIFFのみ対応')
        a=a[...,:3]
        if not np.issubdtype(a.dtype,np.unsignedinteger): raise ValueError('8/16bit整数TIFFのみ対応')
        return a.astype(np.float32)/np.iinfo(a.dtype).max
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB'),dtype=np.float32)/255

def clipping(a):
    # Exact endpoint occupancy of rendered pixels, not raw sensor saturation.
    hi=np.mean(a>=1.,axis=(0,1))
    lo=np.mean(a<=0.,axis=(0,1))
    return hi,lo,float(np.mean(np.any(a>=1.,axis=2)))

def preview(a, size=1600):
    h,w=a.shape[:2]; s=min(1,size/max(h,w))
    return cv2.resize(a,(max(1,round(w*s)),max(1,round(h*s))),interpolation=cv2.INTER_AREA) if s<1 else a.copy()

def u8(a): return np.ascontiguousarray(np.rint(np.clip(a,0,1)*255).astype(np.uint8))
def heat(a): return cv2.cvtColor(cv2.applyColorMap(u8(a),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
def features(a):
    lin=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
    y=lin@np.array([.2126,.7152,.0722],np.float32)
    lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB)
    smooth=cv2.GaussianBlur(lab,(0,0),1.2)
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3)/8
    gy=cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3)/8
    edge=np.sqrt(np.sum(gx*gx+gy*gy,axis=2))
    return y,lab,edge

def analyze(a, mode, threshold=0.25):
    if mode=='Original': return u8(a)
    y,lab,e=features(a)
    if mode=='Luminance': return heat(np.sqrt(y))
    if mode=='Contours':
        levels=np.floor(np.sqrt(y)*12).astype(np.uint8); edges=cv2.Canny(levels*20,10,30)
        out=u8(a)*0.55; out[edges>0]=[255,255,255]; return out.astype(np.uint8)
    if mode=='Chroma': return heat(np.hypot(lab[:,:,1],lab[:,:,2])/100)
    if mode=='Hue':
        hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV); hsv[:,:,2]=np.where(hsv[:,:,1]>.07,1,.35); hsv[:,:,1]=np.where(hsv[:,:,1]>.07,1,0); return u8(cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB))
    scale=max(float(np.percentile(e,99)),1e-5); en=np.clip(e/scale,0,1)
    if mode=='Edges': return heat(en)
    if mode=='LOFE candidates':
        # Weak gradients near stronger gradients, not semantic object boundaries.
        strong=(en>=threshold).astype(np.uint8)
        near=cv2.dilate(strong,np.ones((15,15),np.uint8))>0
        weak=near & (en>=threshold*.15) & (en<threshold*.55)
        out=u8(a).astype(np.float32)*.55
        out[strong>0]=out[strong>0]*.25+np.array([255,145,40])*.75
        out[weak]=out[weak]*.25+np.array([45,210,255])*.75
        return out.astype(np.uint8)
    raise ValueError(mode)

def palette(a,k=5):
    small=preview(a,300); lab=cv2.cvtColor(small,cv2.COLOR_RGB2LAB).reshape(-1,3)
    if len(lab)<k: k=len(lab)
    cv2.setRNGSeed(42)
    _,labels,c=cv2.kmeans(lab,k,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.1),1,cv2.KMEANS_PP_CENTERS)
    counts=np.bincount(labels.ravel(),minlength=k); rgb=u8(cv2.cvtColor(c.reshape(1,-1,3),cv2.COLOR_LAB2RGB))[0]
    return [(tuple(map(int,rgb[i])),float(counts[i]/len(lab))) for i in np.argsort(-counts)]

class VisualSupport:
    """Preview-only, sRGB-assumed image cues; no semantic or gaze inference."""
    def __init__(self,a):
        self._scale_cache={}; self.a=a; self.rgb=u8(a); self.y,self.lab,self.edge=features(a)
        self.light=np.clip(self.lab[:,:,0]/100,0,1)
        self.chroma=np.hypot(self.lab[:,:,1],self.lab[:,:,2])
        small=preview(a,320); x=cv2.cvtColor(small,cv2.COLOR_RGB2LAB).reshape(-1,3)
        cv2.setRNGSeed(42)
        _,_,self.centers=cv2.kmeans(x,min(6,len(x)),None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.1),1,cv2.KMEANS_PP_CENTERS)
        best=np.full(a.shape[:2],np.inf,np.float32); self.groups=np.zeros(a.shape[:2],np.uint8)
        for i,c in enumerate(self.centers):
            d=np.sum((self.lab-c)**2,axis=2); m=d<best; best[m]=d[m]; self.groups[m]=i
        self.colors=u8(cv2.cvtColor(self.centers.reshape(1,-1,3),cv2.COLOR_LAB2RGB))[0]
        self.fractions=np.bincount(self.groups.ravel(),minlength=len(self.colors))/self.groups.size
        # Local contrast across spatial scales, plus chromatic contrast; no center bias.
        s=preview(a,400); l=cv2.cvtColor(s,cv2.COLOR_RGB2LAB); score=np.zeros(s.shape[:2],np.float32)
        for sigma in (3,10,30):
            blur=cv2.GaussianBlur(l,(0,0),sigma); diff=l-blur
            score+=np.sqrt(diff[:,:,0]**2+.5*np.sum(diff[:,:,1:]**2,axis=2))/3
        score=cv2.GaussianBlur(score,(0,0),3); self.attention=cv2.resize(np.clip(score/25,0,1),(a.shape[1],a.shape[0]))
        self.edge_map=np.clip(self.edge/8,0,1)
    def render(self,mode,opacity=.55):
        base=self.rgb
        if mode=='Light': overlay=heat(self.light)
        elif mode=='Color': overlay=self.colors[self.groups]
        elif mode=='Perception': overlay=heat(self.attention)
        elif mode=='Space cues': overlay=heat(self.edge_map)
        else: raise ValueError(mode)
        return np.ascontiguousarray(np.rint(base*(1-opacity)+overlay*opacity).astype(np.uint8))
    def expression(self,opacity=.55):
        # RGB channels indicate separate cues, not a score of artistic quality.
        c=np.clip(self.chroma/90,0,1)
        overlay=u8(np.stack([self.light,c,self.attention],axis=2))
        return np.ascontiguousarray(np.rint(self.rgb*(1-opacity)+overlay*opacity).astype(np.uint8))

DEFAULTS=dict(exposure=0,contrast=0,highlights=0,shadows=0,temperature=0,tint=0,saturation=0,vibrance=0,black=0,white=0,curve=0)
def develop(a,p):
    p={**DEFAULTS,**p}
    if not any(p.values()): return a.copy()
    x=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4).astype(np.float32)
    x*=np.float32(2**(p['exposure']/100))
    t=p['temperature']/100; g=p['tint']/100
    x*=np.array([2**(.5*t+.2*g),2**(-.35*g),2**(-.5*t+.2*g)],np.float32)
    x=np.clip(x,0,1); x=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
    y=x@np.array([.2126,.7152,.0722],np.float32)
    delta=(p['shadows']/100*.45*(1-y)**2*y + p['highlights']/100*.45*y*y*(1-y))
    x+=delta[...,None]; x=(x-.5)*2**(p['contrast']/100)+.5
    x=(x-p['black']/500)/max(.2,1-p['white']/500-p['black']/500)
    x=np.clip(x,0,1); x+=p['curve']/100*(x-.5)*x*(1-x)*2
    y=x@np.array([.2126,.7152,.0722],np.float32)
    sat=1+p['saturation']/100+p['vibrance']/100*(1-(x.max(2)-x.min(2)))
    if np.ndim(sat):sat=np.maximum(sat,0)[...,None]
    return np.ascontiguousarray(np.clip(y[...,None]+(x-y[...,None])*sat,0,1),dtype=np.float32)

SCALES={'Fine':0.002,'Medium':0.01,'Coarse':0.03,'Global':0.08}

def scaled_light(light,scale):
    sigma=max(light.shape)*SCALES[scale]
    # Downsample before broad Gaussian filtering, then restore preview dimensions.
    factor=max(1,int(sigma/4))
    if factor==1:return cv2.GaussianBlur(light,(0,0),sigma)
    h,w=light.shape
    small=cv2.resize(light,(max(1,round(w/factor)),max(1,round(h/factor))),interpolation=cv2.INTER_AREA)
    smooth=cv2.GaussianBlur(small,(0,0),sigma/factor)
    return cv2.resize(smooth,(w,h),interpolation=cv2.INTER_LINEAR)

MODES=['Original','Before','Light','Color','Space cues','Perception','Saliency Map','Saliency Light','Saliency Color','Expression','Contours','Gradient Flow','Tonal Zones','Chroma','Hue','Edges','Edge Direction','Major Lines','LOFE candidates']+[f'{mode} / {scale}' for mode in ('Contours','Gradient Flow','Light','Tonal Zones') for scale in SCALES]
def render_mode(s,mode,interval=10,threshold=.25,smoothing=2,line_width=1,flow_density=25,arrow_width=2):
    scaled=None
    if ' / ' in mode:
        mode,scale=mode.split(' / ',1)
        if scale not in s._scale_cache:s._scale_cache[scale]=scaled_light(s.light,scale)
        scaled=s._scale_cache[scale]
    if mode=='Light' and scaled is not None:return heat(scaled)
    if mode in ['Light','Color','Space cues','Perception']:return s.render(mode,1)
    if mode=='Expression':return s.expression(1)
    if mode=='Saliency Map':return heat(s.attention)
    if mode in ['Saliency Light','Saliency Color']:
        l=cv2.cvtColor(preview(s.a,400),cv2.COLOR_RGB2LAB); score=np.zeros(l.shape[:2],np.float32)
        for sigma in (3,10,30):
            d=l-cv2.GaussianBlur(l,(0,0),sigma); score+=(abs(d[:,:,0]) if mode.endswith('Light') else np.linalg.norm(d[:,:,1:],axis=2))/3
        return heat(cv2.resize(np.clip(cv2.GaussianBlur(score,(0,0),3)/25,0,1),(s.a.shape[1],s.a.shape[0])))
    if mode=='Contours':
        l=scaled*100 if scaled is not None else (cv2.GaussianBlur(s.lab[:,:,0],(0,0),smoothing) if smoothing else s.lab[:,:,0]); z=np.floor(l/interval).astype(np.int16); mask=np.zeros(z.shape,bool); mask[:,1:]|=z[:,1:]!=z[:,:-1]; mask[1:,:]|=z[1:,:]!=z[:-1,:]; out=s.rgb.copy(); mask=cv2.dilate(mask.astype(np.uint8),np.ones((line_width,line_width),np.uint8))>0 if line_width>1 else mask; out[mask]=[255,245,210];return out
    if mode=='Tonal Zones':return heat(np.minimum(np.floor((scaled if scaled is not None else s.light)*10),9)/9)
    if mode in ['Gradient Flow','Edge Direction']:
        l=scaled if scaled is not None else cv2.GaussianBlur(s.light,(0,0),4); gx=cv2.Sobel(l,cv2.CV_32F,1,0);gy=cv2.Sobel(l,cv2.CV_32F,0,1); mag,ang=cv2.cartToPolar(gx,gy,angleInDegrees=True)
        if mode=='Edge Direction':return u8(cv2.cvtColor(np.stack([ang,np.ones_like(ang),np.clip(mag/.3,0,1)],2),cv2.COLOR_HSV2RGB))
        out=s.rgb.copy(); step=max(20,max(l.shape)//flow_density)
        for y in range(step//2,l.shape[0],step):
            for x in range(step//2,l.shape[1],step):
                m=mag[y,x]
                if m>.025:
                    dx,dy=-gx[y,x]/m,-gy[y,x]/m; n=step*.4; cv2.arrowedLine(out,(x,y),(round(x+dx*n),round(y+dy*n)),(255,225,90),arrow_width,cv2.LINE_AA,tipLength=.3)
        return out
    if mode=='Major Lines':
        out=s.rgb.copy(); ed=cv2.Canny(u8(s.light),40,100); lines=cv2.HoughLinesP(ed,1,np.pi/180,45,minLineLength=max(15,min(ed.shape)//10),maxLineGap=12)
        if lines is not None:
            for x,y,X,Y in lines[:,0]:cv2.line(out,(x,y),(X,Y),(100,230,255),1,cv2.LINE_AA)
        return out
    return analyze(s.a,mode,threshold)
