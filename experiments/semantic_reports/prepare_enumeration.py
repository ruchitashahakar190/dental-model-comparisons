"""Audit a separately annotated DENTEX task before new model fitting/inference."""
from experiments.semantic_reports import geometry_config as _study_paths
import pathlib,json,hashlib,collections,random,concurrent.futures
import numpy as np
from PIL import Image
import imagehash
D=_study_paths.D;L=_study_paths.L;S=D/'training_data/quadrant_enumeration';O=D/'enumeration_prepared';O.mkdir(exist_ok=True)
j=json.loads((S/'train_quadrant_enumeration.json').read_text());ann=collections.defaultdict(list)
for a in j['annotations']:
 x,y,w,h=a['bbox'];fdi=10*(a['category_id_1']+1)+a['category_id_2']+1
 ann[a['image_id']].append({'bbox':[x,y,x+w,y+h],'class':a['category_id_1']*8+a['category_id_2'],'fdi':fdi})
def record(a):
 p=S/'xrays'/a['file_name'];im=Image.open(p).convert('RGB');return {'id':'enum_'+pathlib.Path(a['file_name']).stem,'source':'enumeration','image':str(p),'width':im.width,'height':im.height,'truth':ann[a['id']],'pixel_sha256':hashlib.sha256(np.asarray(im.convert('L')).tobytes()).hexdigest(),'phash':str(imagehash.phash(im,hash_size=8))}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:rs=list(ex.map(record,j['images']))
old=json.loads((D/'prepared_v2/records.json').read_text());allr=old+rs;parent={r['id']:r['id'] for r in allr}
def root(x):
 while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
 return x
def union(a,b):
 a,b=root(a),root(b)
 if a!=b:parent[max(a,b)]=min(a,b)
pairs=[]
for i,a in enumerate(allr):
 if i<len(old):start=max(i+1,len(old))
 else:start=i+1
 for b in allr[start:]:
  distance=(int(a['phash'],16)^int(b['phash'],16)).bit_count()
  if distance<=6:
   union(a['id'],b['id']);pairs.append({'a':a['id'],'b':b['id'],'distance':distance,'exact':a['pixel_sha256']==b['pixel_sha256']})
oldroots={root(r['id']) for r in old};eligible=[r for r in rs if root(r['id']) not in oldroots];reused=[r for r in rs if root(r['id']) in oldroots];excluded=[r['id'] for r in reused]
for r in rs:r['similarity_cluster']=root(r['id'])
def grouped(records):
 groups=collections.defaultdict(list)
 for r in records:groups[root(r['id'])].append(r['id'])
 items=list(sorted(groups.values()));random.Random(202611291).shuffle(items);return items
# Data-audit amendment: reuse old-study images ONLY for model fitting/development.
# Reserve every previously unused image for fresh calibration/test evaluation.
spl={k:[] for k in ['train','dev','calibration','test']}
for g in grouped(reused):
 key='dev' if len(spl['dev'])+len(g)<=50 else 'train';spl[key].extend(g)
for g in grouped(eligible):
 key='calibration' if len(spl['calibration'])+len(g)<=125 else 'test';spl[key].extend(g)
assert len(spl['test'])>=80 and len(spl['calibration'])>=100,(len(eligible),{k:len(v) for k,v in spl.items()})
lookup={r['id']:r for r in rs}
for k,ids in spl.items():
 imgs=O/'images'/k;labs=O/'labels'/k;imgs.mkdir(parents=True,exist_ok=True);labs.mkdir(parents=True,exist_ok=True)
 for ident in ids:
  r=lookup[ident];dest=imgs/(ident+'.png')
  if not dest.exists():dest.symlink_to(r['image'])
  lines=[]
  for t in r['truth']:
   x1,y1,x2,y2=t['bbox'];lines.append(f'{t["class"]} {(x1+x2)/2/r["width"]} {(y1+y2)/2/r["height"]} {(x2-x1)/r["width"]} {(y2-y1)/r["height"]}')
  (labs/(ident+'.txt')).write_text('\n'.join(lines)+'\n')
(O/'records.json').write_text(json.dumps(rs,indent=2));(O/'splits.json').write_text(json.dumps(spl,indent=2));names=[str(10*q+n) for q in range(1,5) for n in range(1,9)]
(O/'dentex.yaml').write_text('path: '+str(O)+'\ntrain: images/train\nval: images/dev\ntest: images/test\nnames:\n'+''.join(f'  {i}: "{n}"\n' for i,n in enumerate(names)))
audit={'n_original':len(rs),'n_fresh':len(eligible),'n_reused_development_only':len(reused),'n_annotations':sum(len(r['truth']) for r in rs),'prior_study_similar_development_ids':excluded,'all_similarity_pairs':pairs,'split_counts':{k:len(v) for k,v in spl.items()},'pixel_hash_definition':'SHA256 of decoded grayscale bytes, consistent with original audit','grouping_distance':6,'patient_independence_verified':False,'seed':202611291,'split_sha256':hashlib.sha256((O/'splits.json').read_bytes()).hexdigest(),'new_enumeration_predictions_generated':False}
(L/'metadata/enumeration_split_lock.json').write_text(json.dumps(audit,indent=2));print(json.dumps({k:v for k,v in audit.items() if k!='all_similarity_pairs'},indent=2))
