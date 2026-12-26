"""Label-free image audit and fixed split before new external predictions."""
from experiments.semantic_reports import geometry_config as _study_paths
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
import imagehash
import numpy as np
from PIL import Image

DATA = _study_paths.D
LOG = _study_paths.L
ROOT = DATA/'ufba425'; OUT = ROOT/'prepared'; OUT.mkdir(exist_ok=True)
if (OUT/'splits.json').exists():
    raise RuntimeError('Refusing to overwrite a fresh external split')


def record(path):
    with Image.open(path) as im:
        width, height = im.size; gray = im.convert('L')
        digest = hashlib.sha256(np.asarray(gray).tobytes()).hexdigest()
        phash = str(imagehash.phash(gray, hash_size=8))
    annotation = ROOT/'source/boundinng_boxes'/(path.stem+'.txt')
    truth = []
    for line in annotation.read_text().splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        c = values[0]; assert int(c) == c and 0 <= c < 32
        assert all(np.isfinite(x) and 0 <= x <= 1 for x in values[1:])
        if len(values) == 5:
            _, cx, cy, w, h = values; form = 'box'
            bbox = [(cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height]
        else:
            assert len(values) >= 7 and len(values) % 2 == 1
            points = np.asarray(values[1:]).reshape(-1, 2); form = 'polygon_in_box_release'
            bbox = [points[:, 0].min()*width, points[:, 1].min()*height,
                    points[:, 0].max()*width, points[:, 1].max()*height]
        fdi = 10*(int(c)//8+1)+int(c)%8+1
        truth.append({'class': 0, 'fdi': fdi, 'bbox': [float(x) for x in bbox], 'source_format': form})
    return {'id': 'ufba_'+path.stem, 'source': 'ufba425', 'image': str(path),
        'width': width, 'height': height, 'pixel_sha256': digest, 'phash': phash, 'truth': truth}


paths = sorted((ROOT/'source/numbering_xrays').glob('*.jpg')); assert len(paths) == 425
with ThreadPoolExecutor(max_workers=4) as ex:
    records = list(ex.map(record, paths))
old = []
for path in [DATA/'prepared_v2/records.json', DATA/'enumeration_prepared/records.json', DATA/'akudental/prepared/records.json']:
    old.extend(json.loads(path.read_text()))
parent = {r['id']: r['id'] for r in records+old}


def root(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


def union(a, b):
    a, b = root(a), root(b)
    if a != b:
        parent[max(a, b)] = min(a, b)


matches = []
for i, a in enumerate(records):
    for b in old+records[i+1:]:
        distance = (int(a['phash'], 16)^int(b['phash'], 16)).bit_count()
        if distance <= 6:
            union(a['id'], b['id'])
            matches.append({'a': a['id'], 'b': b['id'], 'distance': distance,
                'decoded_pixel_match': a['pixel_sha256'] == b['pixel_sha256']})
old_groups = {root(r['id']) for r in old}; groups = defaultdict(list); exclusions = []
for r in records:
    r['similarity_cluster'] = root(r['id'])
    if root(r['id']) in old_groups:
        exclusions.append(r['id'])
    else:
        groups[root(r['id'])].append(r['id'])
representatives = sorted(min(ids) for ids in groups.values())
random.Random(2026112991).shuffle(representatives)
assert len(representatives) >= 250
splits = {'calibration': representatives[:150], 'test': representatives[150:]}
(OUT/'records.json').write_text(json.dumps(records, indent=2))
(OUT/'splits.json').write_text(json.dumps(splits, indent=2))
receipt = {'source': 'https://doi.org/10.6084/m9.figshare.29827475.v1', 'license': 'CC BY 4.0',
    'new_source_images': len(records), 'excluded_prior_similar': exclusions,
    'similarity_pairs': matches, 'similarity_threshold': 6,
    'representatives': len(representatives), 'calibration': len(splits['calibration']),
    'test': len(splits['test']), 'seed': 2026112991, 'patient_independence_verified': False,
    'new_predictions_generated': False, 'fitting_or_development_on_this_source': False,
    'polygon_rows_in_box_release': sum(t['source_format'] == 'polygon_in_box_release' for r in records for t in r['truth']),
    'split_sha256': hashlib.sha256((OUT/'splits.json').read_bytes()).hexdigest(), 'created': time.time()}
(LOG/'metadata/ufba425_split_lock.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps({k: v for k, v in receipt.items() if k != 'similarity_pairs'}, indent=2))
