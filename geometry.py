"""Optional geometry estimators. No torch dependency until inference is requested."""
import numpy as np
import cv2
from PIL import Image

DEPTH_MODEL='depth-anything/Depth-Anything-V2-Small-hf'
MOGE_MODEL='microsoft/moge-2-vits-normal'
MODES=('Depth / AI','Volume / Normal AI','Relighting / Clay')
_MODELS={}

def device_for(choice):
    import torch
    if choice=='CUDA' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this PyTorch installation')
    return 'cuda' if choice=='CUDA' or (choice=='Auto' and torch.cuda.is_available()) else 'cpu'

def infer(rgb,backend='Depth Anything V2 Small',device_choice='Auto'):
    import torch
    device=device_for(device_choice)
    key=(backend,device)
    if key not in _MODELS:
        _MODELS.clear()
        if torch.cuda.is_available():torch.cuda.empty_cache()
        if backend=='Depth Anything V2 Small':
            from transformers import AutoImageProcessor,AutoModelForDepthEstimation
            processor=AutoImageProcessor.from_pretrained(DEPTH_MODEL)
            model=AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device).eval()
            _MODELS[key]=(processor,model)
        else:
            from moge.model.v2 import MoGeModel
            model=MoGeModel.from_pretrained(MOGE_MODEL).to(device).eval()
            _MODELS[key]=(None,model)
    processor,model=_MODELS[key]
    h,w=rgb.shape[:2]
    with torch.inference_mode():
        if processor is not None:
            inputs=processor(images=Image.fromarray(rgb),return_tensors='pt')
            inputs={k:v.to(device) for k,v in inputs.items()}
            d=model(**inputs).predicted_depth[0].float().cpu().numpy()
            d=cv2.resize(d,(w,h),interpolation=cv2.INTER_LINEAR)
            return {'depth':d,'near_high':True,'normal':None,'device':device,'backend':backend}
        image=torch.from_numpy(np.ascontiguousarray(rgb)).to(device).float().permute(2,0,1)/255
        # Explicit FP32 avoids CPU autocast mixing half activations with float biases.
        # Keep CUDA in FP32 as well until mixed precision is validated.
        output=model.infer(image,resolution_level=1,use_fp16=False)
        d=output['depth'].detach().float().cpu().numpy().squeeze()
        n=output.get('normal')
        n=n.detach().float().cpu().numpy() if n is not None else None
        if n is not None and n.ndim==3 and n.shape[-1]!=3 and n.shape[0]==3:n=n.transpose(1,2,0)
        mask=output.get('mask')
        if mask is not None:
            valid=mask.detach().cpu().numpy().squeeze().astype(bool)
            d=np.where(valid,d,np.nan)
            if n is not None:n=np.where(valid[...,None],n,np.nan)
        if d.shape!=(h,w):d=cv2.resize(d,(w,h),interpolation=cv2.INTER_NEAREST)
        if n is not None and n.shape[:2]!=(h,w):n=cv2.resize(n,(w,h),interpolation=cv2.INTER_NEAREST)
        return {'depth':d,'near_high':False,'normal':n,'device':device,'backend':backend}

def render(result,mode,shape,light=(-45,35,15,85)):
    h,w=shape
    if result is None or (mode in MODES[1:] and result.get('normal') is None):
        a=np.full((h,w,3),35,np.uint8)
        msg='Run Geometry analysis' if result is None else 'Normals require MoGe-2'
        cv2.putText(a,msg,(12,max(25,h//2)),cv2.FONT_HERSHEY_SIMPLEX,max(.4,min(1,w/650)),(220,220,220),1,cv2.LINE_AA)
        return a
    if mode==MODES[0]:
        d=result['depth'];valid=np.isfinite(d);v=np.zeros(d.shape,np.float32)
        if np.any(valid):
            lo,hi=np.percentile(d[valid],[2,98])
            if hi>lo:
                v[valid]=np.clip((d[valid]-lo)/(hi-lo),0,1)
                if not result['near_high']:v[valid]=1-v[valid]
            else:v[valid]=.5
        return np.repeat(np.rint(v*255).astype(np.uint8)[...,None],3,axis=2)
    n=result['normal'];valid=np.isfinite(n).all(axis=2)
    n=np.nan_to_num(n,nan=0,posinf=0,neginf=0)
    n=n/np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-8)
    if mode==MODES[2]:
        az,el,fill,key=light
        az,el=np.deg2rad([az,el])
        # MoGe OpenCV camera coordinates: x right, y down, z forward.
        # A frontal light points from surface towards camera (-z).
        L=np.array([np.sin(az)*np.cos(el),-np.sin(el),-np.cos(az)*np.cos(el)],np.float32)
        linear=np.clip(fill/100+key/100*np.maximum(0,n@L),0,1)
        srgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
        gray=np.rint(srgb*255).astype(np.uint8)
        gray[~valid]=0
        return np.repeat(gray[...,None],3,axis=2)
    out=np.rint(np.clip(n*.5+.5,0,1)*255).astype(np.uint8);out[~valid]=0
    return out
