"""Frozen aspect sweep: map predictions back to the observed image frame."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image
from .grounded_audit import audit
from .audit_experiment import D,L,M,frozen_cases
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))
ASPECTS=(.8,1.,1.25,1.5,1.75,2.,2.15235562,2.25,2.5,2.75,3.)


def render(image,aspect,max_side=1024):
    w,h=image.size
    if aspect is None:aspect=w/h
    nw,nh=(max_side,round(max_side/aspect)) if aspect>=1 else (round(max_side*aspect),max_side)
    return image.resize((nw,nh),Image.Resampling.BILINEAR),(nw/w,nh/h)


def confidence_score(candidates,power=2):
    confidence=np.zeros(32)
    for c in candidates:
        j=(c['fdi']//10-1)*8+c['fdi']%10-1
        confidence[j]=max(confidence[j],c['confidence'])
    return float((confidence**power).sum())


def main():
    from ultralytics import YOLO
    import torch
    p=argparse.ArgumentParser();p.add_argument('--cohort',choices=['dev','external'],required=True)
    p.add_argument('--name',default=None);p.add_argument('--floor',type=float,default=.05)
    p.add_argument('--dataset',default=None);p.add_argument('--minimal',action='store_true')
    a=p.parse_args();torch.set_num_threads(4)
    names=[a.name] if a.name else ['enum_yolo11s_seed111','enum_yolov8s_seed122']
    rows=[]
    if a.cohort=='dev':
        rec={r['id']:r for r in json.loads((D/'enumeration_prepared/records.json').read_text())}
        ids=json.loads((D/'enumeration_prepared/splits.json').read_text())['dev']
        for ident in ids:
            r=rec[ident];rows.append({**r,'dataset':'DENTEX_dev','condition':'native'})
            stretch=D/'geometry_pilot'/(ident+'_stretch512.png')
            truth=[
                {**t,'bbox':(np.array(t['bbox'])*np.array([512/r['width'],512/r['height']]*2)).tolist()} for t in r['truth']]
            rows.append({**r,'image':str(stretch),'width':512,'height':512,'truth':truth,'dataset':'DENTEX_dev','condition':'square'})
    else:
        for dataset,path in [('DENTEX','enumeration_prepared'),('AKUDENTAL','akudental/prepared'),('UFBA425','ufba425/prepared'),('OPG250','opg250/prepared')]:
            if a.dataset and a.dataset!=dataset:continue
            rec={r['id']:r for r in json.loads((D/path/'records.json').read_text())}
            ids=[r['id'] for r in frozen_cases(dataset) if r['role']=='test']
            rows.extend({**rec[i],'dataset':dataset,'condition':'observed'} for i in ids)
    for name in names:
        suffix=('_'+a.dataset.lower() if a.dataset else '')+('_lowfloor' if a.floor<.05 else '')
        model=YOLO(M/name/'best.pt');dest=L/'results/geometry'/f'sweep_{a.cohort}_{name}{suffix}.jsonl'
        if dest.exists():raise RuntimeError('Refusing overwrite '+str(dest))
        start=time.time()
        with dest.open('w') as f:
            for i,r in enumerate(rows):
                image=Image.open(r['image']).convert('RGB')
                for aspect in ((None,2.15235562) if a.minimal else (None,)+ASPECTS):
                    im,(sx,sy)=render(image,aspect)
                    pr=model.predict(np.asarray(im)[:,:,::-1],imgsz=1024,conf=a.floor,iou=.5,max_det=100,agnostic_nms=True,device='0',verbose=False)[0]
                    assert tuple(pr.orig_shape)==(im.height,im.width)
                    candidates=[{'bbox':(np.array(b)/np.array([sx,sy]*2)).tolist(),'confidence':float(c),'fdi':10*(int(cl)//8+1)+int(cl)%8+1}
                                for b,c,cl in zip(pr.boxes.xyxy.cpu().tolist(),pr.boxes.conf.cpu().tolist(),pr.boxes.cls.cpu().tolist())]
                    entry={'id':r['id'],'dataset':r['dataset'],'condition':r['condition'],'aspect':aspect,'candidates':candidates,
                        'scores':{str(power):confidence_score(candidates,power) for power in (1,2,3)},
                        'metrics':{str(c):audit(candidates,r['truth'],c) for c in (.05,.25,.5,.75)}}
                    f.write(json.dumps(entry)+'\n');f.flush()
                if i%25==0:print(name,a.cohort,i,len(rows),'seconds',round(time.time()-start),flush=True)
        print('Finished',dest,flush=True)


if __name__=='__main__':main()
