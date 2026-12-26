"""SQLite catalog, read-only metadata extraction and explicit XMP exchange."""
import os,json,sqlite3,shutil,subprocess,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
import numpy as np
import engine
from workspace import thumbnail

ROOT=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'TakaLab'
XMP='http://ns.adobe.com/xap/1.0/'
RDF='http://www.w3.org/1999/02/22-rdf-syntax-ns#'
ET.register_namespace('xmp',XMP)
ET.register_namespace('rdf',RDF)
def norm(p):return str(Path(p).resolve())
def signature(p):
    s=Path(p).stat()
    return f'{s.st_size}:{s.st_mtime_ns}'
def rating(v):
    try:
        n=int(v)
        return n if -1<=n<=5 else None
    except (ValueError,TypeError):return None
def xmp_path(p):return Path(p).with_suffix('.xmp')
def read_xmp(p):
    q=xmp_path(p)
    if not q.exists():return None
    root=ET.parse(q).getroot()
    for node in root.iter():
        v=node.get('{'+XMP+'}Rating')
        if v is not None:return rating(v)
        if node.tag=='{'+XMP+'}Rating':return rating(node.text)
    return None
def write_xmp(p,n):
    q=xmp_path(p)
    # Refuse to overwrite an existing sidecar: other applications may own it.
    if q.exists():raise FileExistsError(str(q)+' already exists; export cancelled')
    root=ET.Element('{adobe:ns:meta/}xmpmeta')
    rdf=ET.SubElement(root,'{'+RDF+'}RDF')
    d=ET.SubElement(rdf,'{'+RDF+'}Description',{'{'+RDF+'}about':'','{'+XMP+'}Rating':str(n)})
    with q.open('xb') as f:f.write(ET.tostring(root,encoding='utf-8',xml_declaration=True))
    return q

def metadata(p):
    exe=shutil.which('exiftool')
    if exe:
        try:
            out=subprocess.run([exe,'-j','-G1','-n','-Model','-LensModel','-FocalLength','-FNumber','-ISO','-ExposureTime','-DateTimeOriginal','-Rating','-RatingPercent',p],capture_output=True,timeout=20,check=True)
            d=json.loads(out.stdout)[0]
            return d
        except (OSError,ValueError,subprocess.SubprocessError,IndexError):pass
    try:
        with Image.open(p) as im:
            ex=im.getexif();sub=ex.get_ifd(34665)
            d={k:v for k,v in ex.items()};d.update(sub)
            return {name:str(d[tag]) for tag,name in [(272,'Model'),(42036,'LensModel'),(37386,'FocalLength'),(33437,'FNumber'),(34855,'ISO'),(33434,'ExposureTime'),(36867,'DateTimeOriginal')] if tag in d}
    except Exception:return {}
def field(d,name):
    return next((v for k,v in d.items() if k==name or k.endswith(':'+name)),None)
def cached_thumbnail(p):
    key=hashlib.sha256((norm(p)+'|'+signature(p)+'|256-v1').encode()).hexdigest()
    folder=ROOT/'thumbs';folder.mkdir(parents=True,exist_ok=True)
    q=folder/(key+'.jpg')
    if q.exists():
        try:
            with Image.open(q) as im:return np.ascontiguousarray(np.asarray(im.convert('RGB')))
        except OSError:pass
    a=thumbnail(p)
    tmp=q.with_suffix('.tmp')
    Image.fromarray(a).save(tmp,format='JPEG',quality=88)
    tmp.replace(q)
    return a

class Catalog:
    def __init__(self,root=ROOT):
        root=Path(root);root.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(root/'catalog.sqlite')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS images(path TEXT PRIMARY KEY, sig TEXT, edits TEXT, stars INTEGER, meta TEXT)')
        legacy=root/'edits.json'
        if legacy.exists():
            try:
                d=json.loads(legacy.read_text(encoding='utf-8'))
                if isinstance(d,dict):
                    with self.db:
                        self.db.executemany('INSERT OR IGNORE INTO images(path,edits) VALUES(?,?)',[(norm(p),json.dumps(v)) for p,v in d.items() if isinstance(v,dict)])
            except (OSError,ValueError):pass
    def row(self,p):
        return self.db.execute('SELECT sig,edits,stars,meta FROM images WHERE path=?',(norm(p),)).fetchone()
    def get(self,p):
        r=self.row(p)
        return {**engine.DEFAULTS,**(json.loads(r[1]) if r and r[1] else {})}
    def put(self,p,params):
        with self.db:self.db.execute('INSERT INTO images(path,edits) VALUES(?,?) ON CONFLICT(path) DO UPDATE SET edits=excluded.edits',(norm(p),json.dumps(params)))
    def stars(self,p):
        r=self.row(p);return r[2] if r and r[2] is not None else 0
    def set_stars(self,p,n):
        with self.db:self.db.execute('INSERT INTO images(path,stars) VALUES(?,?) ON CONFLICT(path) DO UPDATE SET stars=excluded.stars',(norm(p),n))
    def meta(self,p):
        r=self.row(p)
        return json.loads(r[3]) if r and r[3] else {}
    def needs_meta(self,p):
        r=self.row(p)
        try:return not r or r[0]!=signature(p) or r[3] is None
        except OSError:return False
    def put_meta(self,p,sig,d):
        with self.db:
            self.db.execute('INSERT INTO images(path,sig,meta) VALUES(?,?,?) ON CONFLICT(path) DO UPDATE SET sig=excluded.sig,meta=excluded.meta',(norm(p),sig,json.dumps(d,default=str)))
            r=self.row(p)
            if r[2] is None:
                n=rating(field(d,'Rating'))
                if n is not None:self.set_stars(p,n)
