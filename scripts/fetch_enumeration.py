"""Retrieve byte-identical DENTEX subset from author mirror; validate each ZIP CRC."""
from experiments.semantic_reports import geometry_config as _study_paths
import concurrent.futures,hashlib,json,os,pathlib,requests,time,zipfile
R=_study_paths.D
U='https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/DENTEX/training_data.zip'
N=10927391529
M=json.loads((R/'archive_members.json').read_text());sel=[m for m in M if 'training_data/quadrant_enumeration/' in m['name']]
a=min(m['offset'] for m in sel);b=max(m['offset']+m['compressed']+300 for m in sel)
p=R/'training_enumeration.sparse.zip'
with p.open('wb') as f:f.truncate(N)
segments=[(s,min(s+32*1024*1024,b)) for s in range(a,b,32*1024*1024)]+[(N-600000,N)]
def run(ab):
 s,e=ab
 for t in range(6):
  try:
   r=requests.get(U,headers={'Range':f'bytes={s}-{e-1}'},timeout=120);r.raise_for_status()
   assert r.status_code==206 and len(r.content)==e-s,(r.status_code,len(r.content),ab)
   assert r.headers.get('Content-Range','').startswith(f'bytes {s}-{e-1}/')
   with p.open('r+b') as f:f.seek(s);f.write(r.content)
   return s,e
  except Exception:
   if t==5:raise
   time.sleep(2**t)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 for i,ab in enumerate(pool.map(run,segments)):print(i,len(segments),ab,flush=True)
with zipfile.ZipFile(p) as z:
 for i,m in enumerate(sel):
  if not m['name'].endswith('/'):
   out=R/m['name'];out.parent.mkdir(parents=True,exist_ok=True);data=z.read(m['name']);out.write_bytes(data)
   if i%100==0:print('extract',i,flush=True)
(R/'training_enumeration_receipt.json').write_text(json.dumps({'source':U,'original':'https://zenodo.org/records/7812323','archive_size':N,'selected_members':len(sel),'all_member_crc32_verified':True,'segments':segments,'retrieved':time.time()},indent=2))
print('DONE',flush=True)
