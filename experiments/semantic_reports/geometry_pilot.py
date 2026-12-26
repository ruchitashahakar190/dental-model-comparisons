"""Paired image-geometry gate using frozen detectors and exact box transforms."""
from experiments.semantic_reports import geometry_config as _study_paths
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image
from .grounded_audit import audit
D=_study_paths.D
L=_study_paths.L
M=_study_paths.M
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))


def variants(record,root):
    image=Image.open(record['image']).convert('RGB');w,h=image.size;out=[]
    def save(name,im,sx,sy,px=0,py=0):
        path=root/(record['id']+'_'+name+'.png');im.save(path)
        truth=[{**t,'bbox':[t['bbox'][0]*sx+px,t['bbox'][1]*sy+py,t['bbox'][2]*sx+px,t['bbox'][3]*sy+py]} for t in record['truth']]
        out.append({'id':record['id'],'variant':name,'image':str(path),'width':im.width,'height':im.height,'truth':truth})
    out.append({**record,'variant':'native'})
    scale=512/max(w,h);rw,rh=round(w*scale),round(h*scale);px=(512-rw)//2;py=(512-rh)//2
    def box(im):
        canvas=Image.new('RGB',(512,512));canvas.paste(im,(px,py));return canvas
    save('letterbox512',box(image.resize((rw,rh),Image.Resampling.BILINEAR)),rw/w,rh/h,px,py)
    stretch=image.resize((512,512),Image.Resampling.BILINEAR);save('stretch512',stretch,512/w,512/h)
    save('restored512',box(stretch.resize((rw,rh),Image.Resampling.BILINEAR)),rw/w,rh/h,px,py)
    # Same content aspect as letterbox, with an extra resize cycle.
    small=image.resize((rw,rh),Image.Resampling.BILINEAR)
    control=small.resize((rw*2,rh*2),Image.Resampling.BILINEAR).resize((rw,rh),Image.Resampling.BILINEAR)
    save('degradation_control',box(control),rw/w,rh/h,px,py)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    work=D/'geometry_pilot';work.mkdir(exist_ok=True);prepared=work/'records.json'
    if args.prepare:
        if prepared.exists():raise RuntimeError('Refusing overwrite')
        records={r['id']:r for r in json.loads((D/'enumeration_prepared/records.json').read_text())};ids=json.loads((D/'enumeration_prepared/splits.json').read_text())['dev']
        rows=[v for i in ids for v in variants(records[i],work)]
        prepared.write_text(json.dumps(rows,indent=2));print('Prepared',len(rows),'paired conditions',flush=True)
    else:
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(4);rows=json.loads(prepared.read_text());out=L/'results/geometry/pilot_predictions.jsonl'
        if out.exists():raise RuntimeError('Refusing overwrite')
        start=time.time();summary={}
        with out.open('w') as f:
            for name in ['enum_yolo11s_seed111','enum_yolov8s_seed122']:
                model=YOLO(M/name/'best.pt');evaluated=[]
                for i,r in enumerate(rows):
                    image=np.asarray(Image.open(r['image']).convert('RGB'))[:,:,::-1]
                    p=model.predict(image,imgsz=1024,conf=.05,iou=.5,max_det=100,agnostic_nms=True,device='0',verbose=False)[0]
                    candidates=[{'bbox':box,'confidence':float(conf),'fdi':10*(int(cl)//8+1)+int(cl)%8+1} for box,conf,cl in zip(p.boxes.xyxy.cpu().tolist(),p.boxes.conf.cpu().tolist(),p.boxes.cls.cpu().tolist())]
                    entry={'id':r['id'],'variant':r['variant'],'model':name,'candidates':candidates,
                        'metrics':{str(c):audit(candidates,r['truth'],confidence=c) for c in [.05,.25,.5,.75]}}
                    evaluated.append(entry);f.write(json.dumps(entry)+'\n');f.flush()
                    if i%50==0:print(name,i,len(rows),flush=True)
                summary[name]={}
                for variant in ['native','letterbox512','stretch512','restored512','degradation_control']:
                    selected=[r for r in evaluated if r['variant']==variant];summary[name][variant]={}
                    for c in [.05,.25,.5,.75]:
                        a=[r['metrics'][str(c)] for r in selected]
                        summary[name][variant][str(c)]={k:float(np.mean([r[k] for r in a])) for k in a[0]}
                print(name,'PRIMARY',json.dumps({v:a['0.25'] for v,a in summary[name].items()}),flush=True)
        (L/'results/geometry/pilot_summary.json').write_text(json.dumps({'status':'Exploratory paired source-development geometry gate','seconds':time.time()-start,'summary':summary},indent=2))
