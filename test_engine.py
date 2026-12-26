import engine
import numpy as np
from PIL import Image
from pathlib import Path
import tempfile
import tifffile

a=np.zeros((120,180,3),np.float32); a[:,:90]=[.8,.2,.1]; a[:,90:]=[.1,.3,.7]; a[40:80,80:100]=.5
for mode in ['Original','Luminance','Contours','Chroma','Hue','Edges','LOFE candidates']:
    r=engine.analyze(a,mode); assert r.shape==a.shape and r.dtype==np.uint8,mode
assert abs(sum(f for _,f in engine.palette(a))-1)<1e-6
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'a.png'; Image.fromarray(engine.u8(a)).save(p); assert engine.load_image(p).shape==a.shape
    p=Path(d)/'a.tiff'; tifffile.imwrite(p,(a*65535).astype(np.uint16),photometric='rgb'); assert np.max(abs(engine.load_image(p)-a))<.0001
print('PASS: 7 modes, palette, PNG, 16-bit TIFF')
s=engine.VisualSupport(a)
for mode in ['Light','Color','Perception','Space cues']:
    assert s.render(mode).shape==a.shape
    assert np.array_equal(s.render(mode,0),s.rgb)
assert abs(s.fractions.sum()-1)<1e-8
print('PASS: VisualSupport modes, opacity, area ratios')
