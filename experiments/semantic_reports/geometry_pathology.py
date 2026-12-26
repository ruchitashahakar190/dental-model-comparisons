"""Paired geometry replication on independently trained dental finding detectors."""
import json,os,time
import numpy as np
from PIL import Image
from .geometry_config import D,L,M
from .geometry_pilot import variants
from .grounded_audit import audit
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))


def main():
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    prepared=D/'prepared_v2';rec={r['id']:r for r in json.loads((prepared/'records.json').read_text())}
    ids=json.loads((prepared/'splits.json').read_text())['dev'];work=D/'geometry_pathology';work.mkdir(exist_ok=True)
    rows=[v for i in ids for v in variants(rec[i],work)]
    out=L/'results/geometry/pathology_pilot.jsonl'
    if out.exists():raise RuntimeError('Refusing overwrite')
    summary={};start=time.time()
    with out.open('w') as f:
        for name in ['yolo11s_seed11','yolov8s_seed22']:
            model=YOLO(M/name/'best.pt');evaluated=[]
            for i,r in enumerate(rows):
                im=np.asarray(Image.open(r['image']).convert('RGB'))[:,:,::-1]
                p=model.predict(im,imgsz=1024,conf=.05,iou=.5,max_det=100,agnostic_nms=True,device='0',verbose=False)[0]
                candidates=[{'bbox':b,'confidence':float(c),'class':int(cl),'fdi':int(cl)}
                    for b,c,cl in zip(p.boxes.xyxy.cpu().tolist(),p.boxes.conf.cpu().tolist(),p.boxes.cls.cpu().tolist())]
                truth=[{**t,'fdi':t['class']} for t in r['truth']]
                entry={'id':r['id'],'variant':r['variant'],'model':name,'candidates':candidates,
                    'metrics':{str(c):audit(candidates,truth,c) for c in [.05,.25,.5,.75]}}
                f.write(json.dumps(entry)+'\n');f.flush();evaluated.append(entry)
                if i%50==0:print(name,i,len(rows),flush=True)
            summary[name]={}
            for variant in ['native','letterbox512','stretch512','restored512','degradation_control']:
                selected=[r for r in evaluated if r['variant']==variant]
                summary[name][variant]={str(c):{k:float(np.mean([r['metrics'][str(c)][k] for r in selected]))
                    for k in selected[0]['metrics'][str(c)]} for c in [.05,.25,.5,.75]}
            print(name,'PRIMARY',json.dumps({v:r['0.25'] for v,r in summary[name].items()}),flush=True)
    (L/'results/geometry/pathology_pilot_summary.json').write_text(json.dumps({'status':'Exploratory paired replication; class labels in fdi field for shared metric implementation',
        'n_images':len(ids),'seconds':time.time()-start,'summary':summary},indent=2))


if __name__=='__main__':main()
