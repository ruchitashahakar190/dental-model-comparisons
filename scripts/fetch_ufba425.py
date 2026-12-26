"""Acquire the authors' public Figshare v1 image/box release with MD5 checks."""
from experiments.semantic_reports import geometry_config as _study_paths
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import zipfile
import requests

DATA = _study_paths.D / 'ufba425'
LOG = _study_paths.L
DATA.mkdir(parents=True, exist_ok=True)
record = requests.get('https://api.figshare.com/v2/articles/29827475/versions/1', timeout=60)
record.raise_for_status(); metadata = record.json()
(DATA/'source_metadata.json').write_text(json.dumps(metadata, indent=2))
assert not metadata['download_disabled']
wanted = {'numbering_xrays.zip', 'boundinng_boxes.zip', 'README.md', 'metadata.csv'}


def fetch(item):
    path = DATA/item['name']
    if not path.exists():
        r = requests.get(item['download_url'], timeout=180); r.raise_for_status(); path.write_bytes(r.content)
    assert path.stat().st_size == item['size']
    assert hashlib.md5(path.read_bytes()).hexdigest() == item['computed_md5']
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            for info in z.infolist():
                target = (DATA/'source'/info.filename).resolve()
                assert target.is_relative_to((DATA/'source').resolve())
            z.extractall(DATA/'source')
    return {'file': item['name'], 'source': item['download_url'], 'bytes': path.stat().st_size,
        'md5': item['computed_md5'], 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


with ThreadPoolExecutor(max_workers=4) as ex:
    receipts = list(ex.map(fetch, [x for x in metadata['files'] if x['name'] in wanted]))
(DATA/'download_receipt.json').write_text(json.dumps({'article': metadata['url'],
    'doi': metadata['doi'], 'version': metadata['version'], 'license': metadata['license'],
    'created': time.time(), 'files': receipts}, indent=2))
print(json.dumps({'files': receipts, 'license': metadata['license']}, indent=2))
