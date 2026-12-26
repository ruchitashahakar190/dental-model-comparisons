"""Frozen new-source replication, with a locked overlap-audited case list."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image
from .geometry_config import D,L,M
from .geometry_pilot import variants
from .grounded_audit import audit
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--seed',type=int)
    p.add_argument('--low-floor',action='store_true');a=p.parse_args();floor=.001 if a.low_floor else .05
    work=D/'geometry_hitl';work.mkdir(exist_ok=True);prepared=work/'records.json'
    if a.prepare:
        if prepared.exists():raise RuntimeError('Refusing overwrite')
        rec={r['id']:r for r in json.loads((D/'hitl598/prepared/records.json').read_text())}
        split=D/'hitl598/prepared/splits.json';ids=json.loads(split.read_text())['test'];rows=[]
        for ident in ids:
            r=rec[ident];rr=variants(r,work)
            # A source-only fixed aspect; oracle native aspect is not consulted.
            square=Image.open(work/(ident+'_stretch512.png')).convert('RGB');rw,rh=512,round(512/2.15235562)
            px,py=0,(512-rh)//2;im=Image.new('RGB',(512,512));im.paste(square.resize((rw,rh),Image.Resampling.BILINEAR),(px,py))
            image=work/(ident+'_source_median512.png');im.save(image)
            truth=[{**t,'bbox':(np.array(t['bbox'])*np.array([rw/r['width'],rh/r['height']]*2)+np.array([px,py]*2)).tolist()} for t in r['truth']]
            rr.append({**r,'variant':'source_median512','image':str(image),'width':512,'height':512,'truth':truth})
            rows.extend(rr)
        prepared.write_text(json.dumps(rows,indent=2))
        (L/'metadata/hitl598_inference_lock.json').write_text(json.dumps({'created':time.time(),'n_cases':len(ids),
            'rendered_records':len(rows),'splits_sha256':hashlib.sha256(split.read_bytes()).hexdigest(),
            'prepared_records_sha256':hashlib.sha256(prepared.read_bytes()).hexdigest(),
            'before_any_new_source_prediction':True},indent=2));print('Prepared',len(rows),'records',flush=True);return
    import torch
    from ultralytics import YOLO
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms.functional import to_tensor
    from torchvision.ops import nms
    torch.set_num_threads(4);rows=json.loads(prepared.read_text())
    models=[('enum_yolo11s_seed111',M/'enum_yolo11s_seed111/best.pt'),('enum_yolov8s_seed122',M/'enum_yolov8s_seed122/best.pt'),
        ('enum_fasterrcnn_seed144',M/'enum_fasterrcnn_seed144.pt'),
        ('enum_fasterrcnn_longside1024',M/'enum_fasterrcnn_seed144.pt'),
        ('geometry_control_last',M/'geometry_yolo11s_control_seed2026112952/last.pt'),
        ('geometry_anisotropic_last',M/'geometry_yolo11s_anisotropic_seed2026112952/last.pt')]
    if a.seed:
        models=[(f'geometry_{condition}_last_seed{a.seed}',M/f'geometry_yolo11s_{condition}_seed{a.seed}/last.pt')
                for condition in ['control','anisotropic']]
    if a.low_floor:
        models=[(name+'_lowfloor',file) for name,file in models
                if name in ['enum_yolo11s_seed111','enum_yolov8s_seed122','enum_fasterrcnn_longside1024']]
    for name,file in models:
        is_rcnn='fasterrcnn' in name
        if is_rcnn:
            fixed='longside1024' in name
            model=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=1024 if fixed else 800,max_size=1024 if fixed else 1600,
                box_score_thresh=floor,box_nms_thresh=.5,box_detections_per_img=100)
            model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,33)
            model.load_state_dict(torch.load(file,map_location='cpu',weights_only=False)['state_dict']);model.cuda().eval()
        else:model=YOLO(file)
        out=L/'results/geometry'/f'hitl_{name}_predictions.jsonl'
        if out.exists():raise RuntimeError('Refusing overwrite')
        start=time.time()
        with out.open('w') as f,torch.inference_mode():
            for i,r in enumerate(rows):
                im=Image.open(r['image']).convert('RGB')
                if is_rcnn:
                    pr=model([to_tensor(im).cuda()])[0];keep=nms(pr['boxes'],pr['scores'],.5)
                    boxes=pr['boxes'][keep].cpu().tolist();scores=pr['scores'][keep].cpu().tolist();classes=(pr['labels'][keep]-1).cpu().tolist()
                else:
                    arr=np.asarray(im)[:,:,::-1]
                    pr=model.predict(arr,imgsz=1024,conf=floor,iou=.5,max_det=100,agnostic_nms=True,device='0',verbose=False)[0]
                    assert tuple(pr.orig_shape)==arr.shape[:2]
                    boxes=pr.boxes.xyxy.cpu().tolist();scores=pr.boxes.conf.cpu().tolist();classes=pr.boxes.cls.cpu().tolist()
                candidates=[{'bbox':b,'confidence':float(c),'fdi':10*(int(cl)//8+1)+int(cl)%8+1} for b,c,cl in zip(boxes,scores,classes)]
                entry={'id':r['id'],'variant':r['variant'],'model':name,'candidates':candidates,
                    'metrics':{str(c):audit(candidates,r['truth'],c) for c in [.05,.25,.5,.75]}}
                f.write(json.dumps(entry)+'\n');f.flush()
                if i%300==0:print(name,i,len(rows),'seconds',round(time.time()-start),flush=True)
        (L/'metadata'/f'hitl_{name}_receipt.json').write_text(json.dumps({'n_renderings':len(rows),'seconds':time.time()-start,
            'model_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'predictions_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
            'prepared_sha256':hashlib.sha256(prepared.read_bytes()).hexdigest(),'confidence_floor':floor},indent=2))
        print('Finished',name,flush=True)
        del model
        torch.cuda.empty_cache()


if __name__=='__main__':main()
