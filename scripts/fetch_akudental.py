"""Download the authors' pinned public release; no accounts or private mirrors."""
from experiments.semantic_reports import geometry_config as _study_paths
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
import requests

COMMIT = '92e2cc3ae5eebc9de509311a3edefb7106fca7dd'
BASE = f'https://raw.githubusercontent.com/melihoz/AKUDENTAL/{COMMIT}/'
D = _study_paths.D / 'akudental/source'
D.mkdir(parents=True, exist_ok=True)


def fetch(relative, target):
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        r = requests.get(BASE+quote(relative, safe='/'), timeout=120); r.raise_for_status()
        target.write_bytes(r.content)
    data = target.read_bytes()
    return {'source_path': relative, 'path': str(target), 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest(),
            'git_blob_sha1': hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()}


receipt = [fetch('AKUDENTAL/akudental_instances.json', D/'akudental_instances.json'),
           fetch('README.md', D/'README.md'), fetch('AKUDENTAL/dataset.yaml', D/'dataset.yaml')]
assert receipt[0]['git_blob_sha1'] == 'ed79749a695e8ec9217a297f8c513146aa18ed9d'
j = json.loads((D/'akudental_instances.json').read_text())
names = sorted({Path(im['file_name'].replace('\\', '/')).name for im in j['images']})
assert len(names) == 333


def image(name):
    return fetch('AKUDENTAL/images/'+name, D/'images'/name)


with ThreadPoolExecutor(max_workers=6) as ex:
    for i, item in enumerate(ex.map(image, names)):
        receipt.append(item)
        if i % 50 == 0:
            print('AKUDENTAL downloaded', i, len(names), flush=True)
out = {'repository': 'https://github.com/melihoz/AKUDENTAL', 'commit': COMMIT,
       'created': time.time(), 'license': 'CC BY-NC-SA 4.0 per author README', 'files': receipt}
(D.parent/'download_receipt.json').write_text(json.dumps(out, indent=2))
print('Done', len(names), 'categories', j['categories'], flush=True)
