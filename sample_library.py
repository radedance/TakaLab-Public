"""Deterministic synthetic calibration scenes; no external assets."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import cv2

W,H=960,640
Y,X=np.mgrid[0:H,0:W].astype(np.float32)
X/=W;Y/=H
def rgb(a):
    return np.repeat(a[...,None],3,axis=2)
def spot(x,y,sx,sy):
    return np.exp(-.5*((X-x)/sx)**2-.5*((Y-y)/sy)**2)
def sphere(direction=1):
    x=(X-.5)/.28;y=(Y-.5)/.42
    z=np.sqrt(np.maximum(0,1-x*x-y*y))
    dot=np.maximum(0,direction*.65*x-.35*y+.67*z)
    return rgb(np.where(x*x+y*y<=1,.07+.86*dot,.12))
def canvas(color):
    im=Image.new('RGB',(W,H),color)
    return im,ImageDraw.Draw(im)
def save(a,p):
    if isinstance(a,Image.Image):a.save(p)
    else:Image.fromarray(np.uint8(np.rint(np.clip(a,0,1)*255))).save(p)
def patterns():
    # Four independent examples for each primary research domain.
    yield 'Lighting','01_gradient_sphere',sphere()
    yield 'Lighting','02_dual_lights',np.clip(rgb(.06+.67*spot(.32,.35,.15,.26)+.28*spot(.72,.62,.19,.25)),0,1)
    yield 'Lighting','03_tonal_steps',rgb(np.broadcast_to(np.minimum(np.floor(X*10),9)/9,(H,W)))
    yield 'Lighting','04_rim_light',rgb(.035+.82*np.exp(-((np.sqrt(((X-.5)/.31)**2+((Y-.5)/.43)**2)-1)/.035)**2)*np.clip((X-.25)*2,0,1))
    im,d=canvas('#234a65')
    d.rectangle((0,0,287,H),fill='#c88039');d.rectangle((288,0,383,H),fill='#e8d2a3')
    yield 'Color','01_area_ratio',im
    hsv=np.stack([X*359,np.ones_like(X)*.8,np.ones_like(X)*.85],axis=2)
    yield 'Color','02_hue_sweep',cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
    hsv=np.stack([np.ones_like(X)*25,X,np.ones_like(X)*.85],axis=2)
    yield 'Color','03_saturation_sweep',cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
    im,d=canvas('#555555')
    for i,c in enumerate(['#cb473d','#349067','#4465cb','#c8a140']):d.rectangle((70+i*220,190,210+i*220,450),fill=c)
    yield 'Color','04_color_islands',im
    im,d=canvas('#24272a')
    for i in range(6):
        q=i*45;d.rectangle((50+q,30+q,W-50-q,H-30-q),outline='#a9a9a9',width=4)
    yield 'Space','01_nested_frames',im
    im,d=canvas('#303030')
    for x in range(-480,1500,100):d.line((x,H,480,180),fill='#bbbbbb',width=3)
    for y in [210,245,300,380,500,630]:d.line((0,y,W,y),fill='#888888',width=3)
    yield 'Space','02_vanishing_point',im
    im,d=canvas('#333333')
    d.ellipse((130,80,620,570),fill='#777777');d.rectangle((390,180,820,510),fill='#b3b3b3')
    yield 'Space','03_occlusion',im
    a=rgb(.5+.3*np.sin(2*np.pi*(X*7+Y*4)))
    yield 'Space','04_diagonal_orientation',a
    im,d=canvas('#484848');d.ellipse((660,120,760,220),fill='#eeeeee')
    yield 'Perception','01_luminance_target',im
    im,d=canvas('#777777');d.ellipse((660,120,760,220),fill='#e83d35')
    yield 'Perception','02_chromatic_target',im
    im,d=canvas('#555555')
    for y in range(50,H,80):
        for x in range(50,W,80):d.ellipse((x-12,y-12,x+12,y+12),fill='#999999')
    d.rectangle((678,278,702,302),fill='#ffffff')
    yield 'Perception','03_popout',im
    yield 'Perception','04_competing_regions',rgb(.12+.6*spot(.25,.35,.045,.06)+.5*spot(.72,.62,.17,.22))
    # Special-purpose exploratory workspaces.
    r=np.sqrt(((X-.5)/.29)**2+((Y-.5)/.43)**2)
    a=np.where(r<1,.40,.40+.34*np.clip((X-.35)*2,0,1))
    yield 'LOFE','01_lost_found_boundary',rgb(a)
    a=np.where(X<.5,.40,.40+.35*Y)
    yield 'LOFE','02_variable_edge',rgb(a)
    im,d=canvas('#303030');d.line((0,H,720,0),fill='#a0a0a0',width=14);d.ellipse((600,100,740,240),fill='#e8ddbf')
    yield 'Composition','01_diagonal_subject',im
    im,d=canvas('#444444');d.rectangle((290,80,670,560),outline='#b0b0b0',width=5);d.ellipse((410,250,550,390),fill='#dddddd')
    yield 'Composition','02_centered_symmetry',im
    yield 'Develop','01_low_key',sphere()*.45
    yield 'Develop','02_high_key',.55+sphere()*.43

def generate(root):
    root=Path(root)
    groups={}
    for group,name,a in patterns():
        p=root/group/(name+'.png')
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            tmp=p.with_suffix('.tmp.png')
            save(a,tmp);tmp.replace(p)
        groups.setdefault(group,[]).append(str(p.resolve()))
    return groups

if __name__=='__main__':
    import sys
    generate(sys.argv[1] if len(sys.argv)>1 else 'samples/generated')
