"""Validate public HITL tooth polygons; preserve source labels and provenance."""
import collections,hashlib,json,time,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import imagehash,numpy as np
from PIL import Image
from .audit_experiment import D,L


def universal_to_fdi(u):
    if 1<=u<=8:return 19-u
    if 9<=u<=16:return 12+u
    if 17<=u<=24:return 55-u
    if 25<=u<=32:return 16+u
    raise ValueError(u)


def main():
    source=D/'hitl598/source';dest=D/'hitl598/prepared';dest.mkdir(exist_ok=True)
    if (dest/'records.json').exists():raise RuntimeError('Refusing overwrite')
    archive=source/'hitl_v1.zip';z=zipfile.ZipFile(archive)
    prefix='Teeth Segmentation JSON/'
    members=[n for n in z.namelist() if n.startswith(prefix)]
    # Extract exactly one representation; PNG representation duplicates images.
    for member in members:
        target=(source/member).resolve()
        if not target.is_relative_to(source.resolve()):raise RuntimeError('Unsafe archive entry')
        z.extract(member,source)
    base=source/'Teeth Segmentation JSON/d2';records=[];excluded=[];source_objects=0;class_centres=collections.defaultdict(list)
    for annotation in sorted((base/'ann').glob('*.json'),key=lambda p:int(p.name.split('.')[0])):
        a=json.loads(annotation.read_text());image=base/'img'/annotation.name[:-5]
        with Image.open(image) as im:w,h=im.size
        assert (w,h)==(a['size']['width'],a['size']['height'])
        truth=[]
        for j,obj in enumerate(a['objects']):
            source_objects+=1;u=int(obj['classTitle']);fdi=universal_to_fdi(u)
            polygon=np.asarray(obj['points']['exterior'],dtype=float)
            if polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3 or not np.isfinite(polygon).all():
                excluded.append({'image':image.name,'object':j,'reason':'invalid_polygon'});continue
            area=.5*abs(np.dot(polygon[:,0],np.roll(polygon[:,1],1))-np.dot(polygon[:,1],np.roll(polygon[:,0],1)))
            lower=polygon.min(0);upper=polygon.max(0)
            if area<=0 or np.any(upper<=lower):
                excluded.append({'image':image.name,'object':j,'reason':'degenerate_polygon'});continue
            if np.any(lower<0) or np.any(upper>np.array([w,h])):raise RuntimeError('Out-of-image polygon')
            bbox=[*lower.tolist(),*upper.tolist()];class_centres[u].append(((lower+upper)/2/[w,h]).tolist())
            truth.append({'fdi':fdi,'bbox':bbox,'universal_class':u,'source_object_id':obj['id'],'polygon_area':float(area)})
        if not truth:excluded.append({'image':image.name,'reason':'no_valid_annotated_teeth'})
        records.append({'id':'hitl_'+image.stem,'image':str(image),'annotation':str(annotation),'source':'HITL598_Lopez2021',
            'width':w,'height':h,'truth':truth})
    def hashes(r):
        with Image.open(r['image']) as im:
            a=im.convert('RGB');sha=hashlib.sha256(a.tobytes()).hexdigest();ph=str(imagehash.phash(a))
        return sha,ph
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r,(sha,ph) in zip(records,pool.map(hashes,records)):r.update(pixel_sha256=sha,phash=ph)
    (dest/'records.json').write_text(json.dumps(records,indent=2))
    report={'created':time.time(),'source_url':'https://www.kaggle.com/api/v1/datasets/download/humansintheloop/teeth-segmentation-on-dental-x-ray-images?datasetVersionNumber=1',
        'provider_page':'https://doctorsintheloop.com/teeth-segmentation-dataset/','license':'CC0-1.0 annotation release; sourceLopez2021',
        'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'archive_bytes':archive.stat().st_size,
        'images':len(records),'source_objects':source_objects,'valid_polygons':sum(len(r['truth']) for r in records),'excluded':excluded,
        'fdi_mapping':{u:universal_to_fdi(u) for u in range(1,33)},
        'class_normalized_centres':{u:{'n':len(v),'median':np.median(v,axis=0).tolist(),'q10':np.quantile(v,.1,axis=0).tolist(),
            'q90':np.quantile(v,.9,axis=0).tolist()} for u,v in class_centres.items()},
        'repeated_classes':{r['id']:dict(c) for r in records
            for c in [collections.Counter(t['fdi'] for t in r['truth'])] if any(v>1 for v in c.values())}}
    (L/'metadata/hitl598_preparation.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['images','source_objects','valid_polygons','excluded','repeated_classes']}),flush=True)


if __name__=='__main__':main()
