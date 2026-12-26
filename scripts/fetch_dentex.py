"""Fetch original DENTEX ZIP members via verified HTTP ranges, without other subsets."""
from experiments.semantic_reports import geometry_config as _study_paths
import concurrent.futures, hashlib, io, json, os, pathlib, requests, struct, time, zipfile, zlib
ROOT=_study_paths.D
URL='https://zenodo.org/api/records/7812323/files/training_data.zip/content'
SIZE=10927391529
class Remote(io.RawIOBase):
 def __init__(self): self.pos=0; self.session=requests.Session()
 def seekable(self): return True
 def readable(self): return True
 def tell(self): return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else SIZE+offset
  return self.pos
 def read(self,n=-1):
  if n<0:n=SIZE-self.pos
  if not n:return b''
  start=self.pos; end=min(SIZE,start+n)-1
  for attempt in range(6):
   try:
    r=self.session.get(URL,headers={'Range':f'bytes={start}-{end}'},timeout=90)
    r.raise_for_status()
    if r.status_code!=206 or len(r.content)!=end-start+1 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('Invalid range response')
    self.pos=end+1;return r.content
   except Exception:
    if attempt==5:raise
    time.sleep(2**attempt)
ROOT.mkdir(parents=True,exist_ok=True)
f=Remote(); z=zipfile.ZipFile(f)
infos=z.infolist()
(ROOT/'archive_members.json').write_text(json.dumps([{'name':i.filename,'bytes':i.file_size,'compressed':i.compress_size,'offset':i.header_offset,'crc32':i.CRC} for i in infos],indent=2))
print('Members',len(infos),flush=True)
for i in infos:
 if i.filename.endswith('.json'):
  p=ROOT/i.filename;p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(z.read(i));print('JSON',i.filename,i.file_size,flush=True)
selected=[i for i in infos if 'quadrant-enumeration-disease' in i.filename and not i.is_dir()]
print('Selected',len(selected),sum(i.file_size for i in selected),flush=True)
if not selected:
 print('Directories',sorted(set(i.filename.split('/')[0] for i in infos)),flush=True);raise SystemExit(0)
def fetch(i):
 p=ROOT/i.filename
 if p.exists() and p.stat().st_size==i.file_size and zlib.crc32(p.read_bytes())==i.CRC:return i.filename
 g=Remote();zz=zipfile.ZipFile(g);data=zz.read(i.filename)
 assert len(data)==i.file_size and zlib.crc32(data)==i.CRC
 p.parent.mkdir(parents=True,exist_ok=True);p.with_suffix(p.suffix+'.part').write_bytes(data);p.with_suffix(p.suffix+'.part').replace(p)
 return i.filename
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 for j,name in enumerate(pool.map(fetch,selected)):
  if j%25==0:print(j,name,flush=True)
print('DONE',len(selected),flush=True)
