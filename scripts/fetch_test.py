from experiments.semantic_reports import geometry_config as _study_paths
import pathlib,requests,zipfile,hashlib,json,time
R=_study_paths.D;R.mkdir(parents=True,exist_ok=True)
u='https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/DENTEX/test_data.zip'
p=R/'official_test_data.zip'
if not p.exists():
 with requests.get(u,stream=True,timeout=120) as r:
  r.raise_for_status()
  with p.with_suffix('.part').open('wb') as f:
   for b in r.iter_content(8*1024*1024):f.write(b)
 p.with_suffix('.part').replace(p)
sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha=='ed396d6daa133264ddb0ecdbed3f963868d2a31344ba0fab929a6a1773d82ce2',sha
with zipfile.ZipFile(p) as z:
 print('members',len(z.infolist()),flush=True);print(z.namelist()[:6],flush=True);z.extractall(R/'official_test')
(R/'official_test_receipt.json').write_text(json.dumps({'url':u,'sha256':sha,'bytes':p.stat().st_size,'retrieved':time.time()},indent=2))
print('DONE',flush=True)
