"""Preview-resolution binary selection masks. No UI or GPU dependency."""
import base64
import numpy as np
import cv2

def point(shape,p):
    h,w=shape
    return (min(w-1,max(0,round(p[0]*(w-1)))),min(h-1,max(0,round(p[1]*(h-1)))))

def rectangle(shape,box):
    h,w=shape;x0,y0,x1,y1=box
    out=np.zeros(shape,np.uint8)
    out[int(y0*h):min(h,max(int(y0*h)+1,int(np.ceil(y1*h)))),int(x0*w):min(w,max(int(x0*w)+1,int(np.ceil(x1*w))))]=1
    return out

def stroke(mask,start,end,radius,erase=False):
    a,b=point(mask.shape,start),point(mask.shape,end)
    value=0 if erase else 1
    radius=max(1,int(radius))
    cv2.line(mask,a,b,value,2*radius)
    cv2.circle(mask,a,radius,value,-1);cv2.circle(mask,b,radius,value,-1)

def polygon(shape,points):
    out=np.zeros(shape,np.uint8)
    if len(points)>=3:cv2.fillPoly(out,[np.asarray([point(shape,p) for p in points],np.int32)],1)
    return out

def light_range(lab,low,high):
    low,high=sorted((low,high))
    return ((lab[:,:,0]>=low)&(lab[:,:,0]<=high)).astype(np.uint8)

def color_range(lab,p,tolerance):
    x,y=point(lab.shape[:2],p)
    return (np.linalg.norm(lab-lab[y,x],axis=2)<=tolerance).astype(np.uint8)

def combine(old,new,mode):
    if mode=='Add':return np.maximum(old,new)
    if mode=='Subtract':return old & (1-new)
    if mode=='Intersect':return old & new
    return new.copy()

def encode(mask):
    return {'shape':list(mask.shape),'bits':base64.b64encode(np.packbits(mask.ravel()).tobytes()).decode('ascii')}

def decode(data,shape):
    if tuple(data['shape'])!=tuple(shape):raise ValueError('Mask resolution mismatch')
    n=int(np.prod(shape));raw=base64.b64decode(data['bits'],validate=True)
    if len(raw)!=(n+7)//8:raise ValueError('Invalid mask size')
    return np.unpackbits(np.frombuffer(raw,np.uint8),count=n).reshape(shape).copy()
