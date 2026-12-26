"""Prepare audited DENTEX splits. No model predictions are examined here."""
from experiments.semantic_reports import geometry_config as _study_paths
import collections,concurrent.futures,hashlib,json,pathlib,random
import numpy as np
from PIL import Image
import imagehash
D=_study_paths.D
L=_study_paths.L
A=D/'training_data/quadrant-enumeration-disease'
a=json.loads((A/'train_quadrant_enumeration_disease.json').read_text())
ann=collections.defaultdict(list)
for x in a['annotations']:ann[x['image_id']].append(x)
records=[]
for im in a['images']:
 boxes=[]
 for x in ann[im['id']]:
  b=x['bbox'];boxes.append({'bbox':[b[0],b[1],b[0]+b[2],b[1]+b[3]],'class':x['category_id_3'],'fdi':10*(x['category_id_1']+1)+x['category_id_2']+1})
 records.append({'id':im['file_name'][:-4],'source':'training','image':str(A/'xrays'/im['file_name']),'width':im['width'],'height':im['height'],'truth':boxes})
# Test raw labels have extra treatment-oriented categories. Only unambiguous literal
# labels 6-gomulu,1-curuk,7-lezyon are primary endpoints. Do NOT assume 3-kanal=deep caries.
raw_counts=collections.Counter()
for p in sorted((D/'official_test/disease/label').glob('*.json')):
 v=json.loads(p.read_text());boxes=[]
 for s in v['shapes']:
  label=s['label'];prefix=int(label.split('-')[0]);raw_counts[label.rsplit('-',1)[0]]+=1
  if prefix not in {1,6,7}:continue
  points=np.asarray(s['points'],dtype=float);lo=points.min(0);hi=points.max(0)
  boxes.append({'bbox':[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])],'class':{6:0,1:1,7:2}[prefix],'fdi':int(label.rsplit('-',1)[1]),'raw_label':label})
 im=D/'official_test/disease/input'/p.with_suffix('.png').name
 records.append({'id':p.stem,'source':'official_test','image':str(im),'width':v['imageWidth'],'height':v['imageHeight'],'truth':boxes})
v=json.loads((D/'validation_triple.json').read_text());va=collections.defaultdict(list)
for x in v['annotations']:va[x['image_id']].append(x)
for im in v['images']:
 boxes=[]
 for x in va[im['id']]:
  b=x['bbox'];boxes.append({'bbox':[b[0],b[1],b[0]+b[2],b[1]+b[3]],'class':x['category_id_3'],'fdi':10*(x['category_id_1']+1)+x['category_id_2']+1})
 records.append({'id':im['file_name'][:-4],'source':'official_validation','image':str(D/'official_validation/validation_data/quadrant_enumeration_disease/xrays'/im['file_name']),'width':im['width'],'height':im['height'],'truth':boxes})
assert len(records)==1005

def digest(r):
 p=pathlib.Path(r['image']);data=p.read_bytes()
 with Image.open(p) as im:
  assert im.size==(r['width'],r['height'])
  ph=str(imagehash.phash(im));pix=hashlib.sha256(np.asarray(im.convert('L')).tobytes()).hexdigest()
 return {'id':r['id'],'sha256':hashlib.sha256(data).hexdigest(),'pixel_sha256':pix,'phash':ph}
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:hashes=list(ex.map(digest,records))
parents=list(range(len(records)))
def root(i):
 while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
 return i
def union(i,j):
 x,y=root(i),root(j)
 if x!=y:parents[y]=x
pairs=[];near=[]
for i in range(len(records)):
 for j in range(i):
  d=(int(hashes[i]['phash'],16)^int(hashes[j]['phash'],16)).bit_count()
  same=hashes[i]['pixel_sha256']==hashes[j]['pixel_sha256']
  if same or d<=6:union(i,j);pairs.append({'a':records[j]['id'],'b':records[i]['id'],'phash_distance':d,'exact_pixels':same})
  if d<=12:near.append({'a':records[j]['id'],'b':records[i]['id'],'phash_distance':d,'exact_pixels':same})
groups=collections.defaultdict(list)
for i in range(len(records)):groups[root(i)].append(i)
# Preserve the official test set; remove any training member of an image-similarity
# cluster that intersects it. No claim of patient- or institution-disjointness.
train_groups=[];excluded=[]
for g in groups.values():
 if any(records[i]['source'] in ['official_test','official_validation'] for i in g):
  excluded.extend(records[i]['id'] for i in g if records[i]['source']=='training')
 else:train_groups.append(g)
rng=random.Random(20261129);rng.shuffle(train_groups)
splits={k:[] for k in ['train','dev','calibration','test','transfer']}
for g in train_groups:
 k='train' if len(splits['train'])<400 else 'dev' if len(splits['dev'])<50 else 'calibration' if len(splits['calibration'])<100 else 'test'
 splits[k].extend(records[i]['id'] for i in g)
splits['test'].extend(r['id'] for r in records if r['source']=='official_validation')
splits['transfer']=[r['id'] for r in records if r['source']=='official_test']
# Cluster IDs, source and image hashes are kept for auditing and grouped intervals.
for i,r in enumerate(records):r['similarity_cluster']=min(records[j]['id'] for j in groups[root(i)]);r.update(hashes[i])
prepared=D/'prepared_v2';prepared.mkdir(exist_ok=True)
(prepared/'records.json').write_text(json.dumps(records,indent=2));(prepared/'splits.json').write_text(json.dumps(splits,indent=2))
lookup={r['id']:r for r in records}
for split,ids in splits.items():
 images=prepared/'images'/split;labels=prepared/'labels'/split;images.mkdir(parents=True,exist_ok=True);labels.mkdir(parents=True,exist_ok=True)
 for name in ids:
  r=lookup[name];link=images/(name+'.png')
  if not link.exists():link.symlink_to(r['image'])
  lines=[]
  for t in r['truth']:
   x1,y1,x2,y2=t['bbox'];w=r['width'];h=r['height']
   lines.append(f"{t['class']} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
  (labels/(name+'.txt')).write_text('\n'.join(lines)+'\n' if lines else '')
# Test labels intentionally have only the three primary categories; do not use
# model.val(test) to report a four-class challenge-comparable mAP.
(prepared/'dentex.yaml').write_text(f'path: {prepared}\ntrain: images/train\nval: images/dev\nnames:\n  0: impacted\n  1: caries\n  2: periapical_lesion\n  3: deep_caries\n')
report={'n_records':len(records),'split_counts':{k:len(v) for k,v in splits.items()},'excluded_training_overlap':excluded,'duplicate_pairs':pairs,'near_pairs':near,'test_raw_label_counts':dict(raw_counts),'primary_classes':[0,1,2],'test_mapping':{'6-gömülü':'Impacted','1-çürük':'Caries','7-lezyon':'Periapical Lesion'},'unresolved_mapping':'Raw 3-kanal denotes root canal; no unverified mapping to Deep Caries is used.','patient_ids_available':False,'site_ids_available':False,'seed':20261129,'phash_cluster_distance':6,'class_counts':{s:dict(collections.Counter(str(t['class']) for x in ids for t in lookup[x]['truth'])) for s,ids in splits.items()}}
(L/'results/data_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps({k:v for k,v in report.items() if k not in ['near_pairs']},indent=2,ensure_ascii=False),flush=True)
