"""Fetch the public author release; no credentials or restricted data."""
from experiments.semantic_reports import geometry_config as _study_paths
import hashlib,json,time,urllib.request,zipfile
from pathlib import Path
D=_study_paths.D / 'opg250'
L=_study_paths.L
D.mkdir(parents=True,exist_ok=True)
metadata=json.loads((L/'metadata/opg250_source_metadata.json').read_text())
file=metadata['files'][0];destination=D/'Dataset-v1.zip'
if not destination.exists():
    temporary=destination.with_suffix('.zip.part')
    with urllib.request.urlopen(file['links']['self'],timeout=90) as response,temporary.open('wb') as out:
        while block:=response.read(4*1024*1024):out.write(block)
    temporary.rename(destination)
assert destination.stat().st_size==file['size']
md5=hashlib.md5(destination.read_bytes()).hexdigest()
assert 'md5:'+md5==file['checksum']
source=D/'source';source.mkdir(exist_ok=True)
with zipfile.ZipFile(destination) as z:
    assert z.testzip() is None
    for name in z.namelist():
        path=(source/name).resolve();assert path.is_relative_to(source.resolve())
    z.extractall(source);members=z.namelist()
receipt={'created':time.time(),'source':'https://zenodo.org/records/10538750','license':'CC BY4.0',
    'file_size':destination.stat().st_size,'md5':md5,'zip_crc_pass':True,'members':members,
    'evaluation_status':'Additional fixed-method cohort planned before UFBA outcomes; mixed-source release needs cross-release similarity audit',
    'patient_or_hospital_independence_claimed':False}
(L/'metadata/opg250_download_receipt.json').write_text(json.dumps(receipt,indent=2))
print('Verified public OPG250 archive:',len(members),'members',flush=True)
print('\n'.join(members[:30]),flush=True)
