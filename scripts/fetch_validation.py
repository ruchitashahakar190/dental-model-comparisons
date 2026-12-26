from experiments.semantic_reports import geometry_config as _study_paths
import requests,pathlib,hashlib,zipfile,json,time
D=_study_paths.D;u='https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/DENTEX/validation_data.zip';p=D/'official_validation_data.zip'
with requests.get(u,stream=True,timeout=90) as r:
 r.raise_for_status()
 with p.open('wb') as f:
  for b in r.iter_content(4*1024*1024):f.write(b)
sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha=='6370bb4f1024bd610cde13242a465cb2eff195fc02f56ac22126555e7edc7bc3'
with zipfile.ZipFile(p) as z:print(z.namelist()[:8]);z.extractall(D/'official_validation')
(D/'official_validation_receipt.json').write_text(json.dumps({'url':u,'sha256':sha,'time':time.time()},indent=2));print('DONE')
