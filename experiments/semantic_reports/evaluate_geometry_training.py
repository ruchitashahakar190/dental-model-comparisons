"""Evaluate both fixed-epoch and native-validation matched training baselines."""
import argparse,json,os,time
import numpy as np
from PIL import Image
from .audit_experiment import D,L,M,frozen_cases
from .geometry_sweep import render
from .grounded_audit import audit
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))


def main():
    import torch
    from ultralytics import YOLO
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=2026112952);p.add_argument('--last-only',action='store_true')
    args=p.parse_args();torch.set_num_threads(4)
    pilot=[{**r,'dataset':'DENTEX_dev','stage':'pilot','aspect':None} for r in json.loads((D/'geometry_pilot/records.json').read_text())]
    external=[]
    for dataset,path in [('DENTEX','enumeration_prepared'),('AKUDENTAL','akudental/prepared'),('UFBA425','ufba425/prepared'),('OPG250','opg250/prepared')]:
        rec={r['id']:r for r in json.loads((D/path/'records.json').read_text())}
        for c in frozen_cases(dataset):
            if c['role']!='test':continue
            for aspect in [None,2.15235562]:
                external.append({**rec[c['id']],'dataset':dataset,'stage':'external','aspect':aspect,'variant':'observed_original' if aspect is None else 'fixed_source_median'})
    rows=pilot+external
    for condition in ['control','anisotropic']:
        for checkpoint in (['last'] if args.last_only else ['last','best']):
            name=f'geometry_yolo11s_{condition}_seed{args.seed}';model=YOLO(M/name/(checkpoint+'.pt'))
            suffix='' if args.seed==2026112952 else f'_seed{args.seed}'
            out=L/'results/geometry'/f'training_{condition}_{checkpoint}{suffix}_predictions.jsonl'
            if out.exists():raise RuntimeError('Refusing overwrite')
            start=time.time()
            with out.open('w') as f:
                for i,r in enumerate(rows):
                    im=Image.open(r['image']).convert('RGB')
                    if r['aspect'] is not None:im,(sx,sy)=render(im,r['aspect'])
                    else:sx=sy=1.
                    arr=np.asarray(im)[:,:,::-1]
                    p=model.predict(arr,imgsz=1024,conf=.05,iou=.5,max_det=100,agnostic_nms=True,device='0',verbose=False)[0]
                    assert tuple(p.orig_shape)==arr.shape[:2]
                    candidates=[{'bbox':(np.array(b)/np.array([sx,sy]*2)).tolist(),'confidence':float(c),'fdi':10*(int(cl)//8+1)+int(cl)%8+1}
                        for b,c,cl in zip(p.boxes.xyxy.cpu().tolist(),p.boxes.conf.cpu().tolist(),p.boxes.cls.cpu().tolist())]
                    entry={k:r[k] for k in ['id','dataset','stage','aspect','variant']};entry.update({'candidates':candidates,
                        'metrics':{str(c):audit(candidates,r['truth'],c) for c in [.05,.25,.5,.75]}})
                    f.write(json.dumps(entry)+'\n');f.flush()
                    if i%200==0:print(condition,checkpoint,i,len(rows),'seconds',round(time.time()-start),flush=True)


if __name__=='__main__':main()
