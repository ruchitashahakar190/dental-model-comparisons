"""Audit a public external dental source before frozen-model inference."""
from experiments.semantic_reports import geometry_config as _study_paths
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import time
import imagehash
import numpy as np
from PIL import Image

D = _study_paths.D
L = _study_paths.L
S = D/'akudental/source'; O = D/'akudental/prepared'; O.mkdir(exist_ok=True)
if (O/'splits.json').exists():
    raise RuntimeError('Refusing to overwrite audited split')
j = json.loads((S/'akudental_instances.json').read_text())
catmap = {c['id']: int(re.match(r'\d+', c['name'])[0]) for c in j['categories'] if re.match(r'\d+', c['name'])}
assert set(catmap.values()) == {10*q+n for q in range(1, 5) for n in range(1, 9)}
annotations = defaultdict(list)
for a in j['annotations']:
    if a['category_id'] not in catmap:
        continue
    assert a['iscrowd'] == 0
    x, y, w, h = a['bbox']; fdi = catmap[a['category_id']]
    annotations[a['image_id']].append({'bbox': [x, y, x+w, y+h], 'class': 0, 'fdi': fdi})


def record(im):
    path = S/'images'/Path(im['file_name'].replace('\\', '/')).name
    with Image.open(path) as image:
        assert image.size == (im['width'], im['height'])
        gray = image.convert('L')
        pixel_sha = hashlib.sha256(np.asarray(gray).tobytes()).hexdigest()
        phash = str(imagehash.phash(gray, hash_size=8))
    return {'id': 'aku_'+str(im['id']), 'image': str(path), 'source': 'akudental',
        'width': im['width'], 'height': im['height'], 'truth': annotations[im['id']],
        'pixel_sha256': pixel_sha, 'phash': phash}


with ThreadPoolExecutor(max_workers=4) as ex:
    records = list(ex.map(record, j['images']))
old = json.loads((D/'prepared_v2/records.json').read_text())+json.loads((D/'enumeration_prepared/records.json').read_text())
all_records = old+records; parent = {r['id']: r['id'] for r in all_records}


def root(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


def union(a, b):
    a, b = root(a), root(b)
    if a != b:
        parent[max(a, b)] = min(a, b)


pairs = []
for i, a in enumerate(all_records):
    for b in all_records[max(i+1, len(old)) if i < len(old) else i+1:]:
        distance = (int(a['phash'], 16)^int(b['phash'], 16)).bit_count()
        exact = a['pixel_sha256'] == b['pixel_sha256']
        if distance <= 6 or exact:
            union(a['id'], b['id']); pairs.append({'a': a['id'], 'b': b['id'], 'distance': distance, 'exact': exact})
old_roots = {root(r['id']) for r in old}; groups = defaultdict(list); overlap = []
for r in records:
    r['similarity_cluster'] = root(r['id'])
    if root(r['id']) in old_roots:
        overlap.append(r['id'])
    else:
        groups[root(r['id'])].append(r['id'])
ids = sorted(min(v) for v in groups.values()); random.Random(202611294).shuffle(ids)
ncal = 150 if len(ids) >= 300 else 125
assert len(ids)-ncal >= 80, len(ids)
splits = {'calibration': ids[:ncal], 'test': ids[ncal:]}
(O/'records.json').write_text(json.dumps(records, indent=2)); (O/'splits.json').write_text(json.dumps(splits, indent=2))
receipt = {'created': time.time(), 'source_commit': '92e2cc3ae5eebc9de509311a3edefb7106fca7dd',
    'n_images': len(records), 'n_tooth_boxes': sum(len(r['truth']) for r in records),
    'excluded_prior_source_overlap': overlap, 'similarity_pairs': pairs,
    'n_nonoverlap_groups': len(ids), 'split_counts': {k: len(v) for k, v in splits.items()},
    'seed': 202611294, 'fitting_on_external_data': False, 'predictions_generated': False,
    'split_sha256': hashlib.sha256((O/'splits.json').read_bytes()).hexdigest(),
    'reference_scope': 'Unique FDI presence among32 tooth categories; exclude bridge/filling-crown/implant categories',
    'repeated_fdi_images': [r['id'] for r in records if len(r['truth']) != len({t['fdi'] for t in r['truth']})]}
(L/'metadata/akudental_split_lock.json').write_text(json.dumps(receipt, indent=2))
print({k: v for k, v in receipt.items() if k not in ['similarity_pairs', 'repeated_fdi_images']}, flush=True)
