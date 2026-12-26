"""Audit a supplementary mixed-source release before frozen model inference."""
from experiments.semantic_reports import geometry_config as _study_paths
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,random,time
from pathlib import Path
import imagehash
import numpy as np
from PIL import Image

D=_study_paths.D
L=_study_paths.L
root=D/'opg250';out=root/'prepared';out.mkdir(exist_ok=True)
if (out/'splits.json').exists():raise RuntimeError('Refusing overwrite')
base=next((root/'source').iterdir())/'dataset'


def record(annotation):
    a=json.loads(annotation.read_text());folder=annotation.parent.parent
    candidates=[p for p in (folder/'OPGs').iterdir() if p.stem.lower()==annotation.stem.lower()]
    assert len(candidates)==1,(annotation,candidates)
    image=candidates[0]
    with Image.open(image) as im:
        w,h=im.size;gray=im.convert('L');sha=hashlib.sha256(np.asarray(gray).tobytes()).hexdigest();phash=str(imagehash.phash(gray,hash_size=8))
    truth=[];ambiguous=[]
    for shape in a['shapes']:
        fdi=shape.get('group_id')
        if not isinstance(fdi,int) or fdi//10 not in [1,2,3,4] or fdi%10 not in range(1,9):
            ambiguous.append({'group_id':fdi,'label':shape.get('label')});continue
        points=np.asarray(shape['points'],dtype=float);assert points.ndim==2 and points.shape[1]==2 and np.all(np.isfinite(points))
        box=[float(points[:,0].min()),float(points[:,1].min()),float(points[:,0].max()),float(points[:,1].max())]
        truth.append({'fdi':fdi,'bbox':box,'class':(fdi//10-1)*8+fdi%10-1})
    return {'id':'opg_'+folder.name.replace(' ','')+'_'+image.stem,'source':'opg250',
        'source_folder':folder.name,'image':str(image),'annotation':str(annotation),
        'width':w,'height':h,'pixel_sha256':sha,'phash':phash,'truth':truth,'ambiguous_instances':ambiguous}


with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(record,sorted(base.rglob('*.json'))))
assert len(records)==250
old=[]
for p in [D/'prepared_v2/records.json',D/'enumeration_prepared/records.json',D/'akudental/prepared/records.json',D/'ufba425/prepared/records.json']:
    old.extend(json.loads(p.read_text()))
parent={r['id']:r['id'] for r in records+old}
def find(x):
    while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
    return x
def union(x,y):
    x,y=find(x),find(y)
    if x!=y:parent[max(x,y)]=min(x,y)
matches=[]
for j,a in enumerate(records):
    for b in old+records[j+1:]:
        distance=(int(a['phash'],16)^int(b['phash'],16)).bit_count()
        if distance<=6:
            union(a['id'],b['id']);matches.append({'a':a['id'],'b':b['id'],'distance':distance,
                'decoded_pixel_match':a['pixel_sha256']==b['pixel_sha256']})
prior={find(r['id']) for r in old};groups=defaultdict(list);exclusions=[]
for r in records:
    r['similarity_cluster']=find(r['id']);reasons=[]
    if find(r['id']) in prior:reasons.append('similarity_cluster_contains_prior_source')
    if r['ambiguous_instances']:reasons.append('unmapped_tooth_identifier_in_source')
    if reasons:exclusions.append({'id':r['id'],'reasons':reasons,'ambiguous_instances':r['ambiguous_instances']})
    else:groups[find(r['id'])].append(r['id'])
representatives=sorted(min(v) for v in groups.values());random.Random(2026112994).shuffle(representatives)
assert len(representatives)>=100,'Archive audit retained; insufficient source-disjoint representatives for planned additional test'
ncal=min(100,len(representatives)//2);splits={'calibration':representatives[:ncal],'test':representatives[ncal:]}
(out/'records.json').write_text(json.dumps(records,indent=2));(out/'splits.json').write_text(json.dumps(splits,indent=2))
receipt={'created':time.time(),'source':'https://zenodo.org/records/10538750','license':'CC BY4.0 as stated in author release',
    'mixed_source_release':True,'hospital_independence_claimed':False,'patient_independence_verified':False,
    'new_images':len(records),'exclusions':exclusions,'similarity_pairs':matches,'distance_threshold':6,
    'representatives':len(representatives),'calibration':ncal,'test':len(splits['test']),'seed':2026112994,
    'split_sha256':hashlib.sha256((out/'splits.json').read_bytes()).hexdigest(),
    'evaluation_plan':'Supplementary fixed-method validation; same frozen v2 methods, scoring, alpha, drafts, budgets, endpoints; no fitting or method selection',
    'all_prior_sources_including_UFBA_audited':True,'predictions_generated':False}
(L/'metadata/opg250_split_lock.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({k:v for k,v in receipt.items() if k not in ['similarity_pairs','exclusions']},indent=2),flush=True)
