"""Matched-canvas2x2 geometry/information-resolution experiment."""
import argparse,json,os,time
import numpy as np
from PIL import Image
from .geometry_config import D,L,M
from .grounded_audit import audit
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))


def factorial(r):
    im=Image.open(r['image']).convert('RGB');w,h=im.size;rows=[('native',im,r['truth'])]
    for resolution in [512,1024]:
        rw,rh=round(resolution*w/max(w,h)),round(resolution*h/max(w,h));px,py=(resolution-rw)//2,(resolution-rh)//2
        canvas=Image.new('RGB',(resolution,resolution));canvas.paste(im.resize((rw,rh),Image.Resampling.BILINEAR),(px,py))
        factor=1024/resolution
        truth=[{**t,'bbox':(np.array(t['bbox'])*np.array([rw/w,rh/h]*2)*factor+np.array([px,py]*2)*factor).tolist()} for t in r['truth']]
        if resolution==512:canvas=canvas.resize((1024,1024),Image.Resampling.BILINEAR)
        rows.append((f'preserve_{resolution}',canvas,truth))
        square=im.resize((resolution,resolution),Image.Resampling.BILINEAR)
        if resolution==512:square=square.resize((1024,1024),Image.Resampling.BILINEAR)
        truth=[{**t,'bbox':(np.array(t['bbox'])*np.array([1024/w,1024/h]*2)).tolist()} for t in r['truth']]
        rows.append((f'stretch_{resolution}',square,truth))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--cohort',choices=['dev','hitl'],required=True);args=p.parse_args()
    import torch
    from ultralytics import YOLO
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms.functional import to_tensor
    from torchvision.ops import nms
    torch.set_num_threads(4);prepared=D/('enumeration_prepared' if args.cohort=='dev' else 'hitl598/prepared')
    rec={r['id']:r for r in json.loads((prepared/'records.json').read_text())}
    ids=json.loads((prepared/'splits.json').read_text())['dev' if args.cohort=='dev' else 'test']
    names=['enum_yolo11s_seed111','enum_yolov8s_seed122','rcnn_stock','rcnn_long1024','rcnn_long1600',
           'geometry_control_last','geometry_anisotropic_last']
    for name in names:
        rcnn=name.startswith('rcnn')
        if rcnn:
            size=1024 if name.endswith('1024') else 1600
            model=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=800 if name=='rcnn_stock' else size,
                max_size=size,box_score_thresh=.05,box_nms_thresh=.5,box_detections_per_img=100)
            model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,33)
            model.load_state_dict(torch.load(M/'enum_fasterrcnn_seed144.pt',map_location='cpu',weights_only=False)['state_dict']);model.cuda().eval()
        else:
            file=M/name/'best.pt' if name.startswith('enum') else M/f'geometry_yolo11s_{name.split("_")[1]}_seed2026112952/last.pt'
            model=YOLO(file)
        out=L/'results/geometry'/f'factorial_{args.cohort}_{name}.jsonl'
        if out.exists():raise RuntimeError('Refusing overwrite')
        start=time.time()
        with out.open('w') as f,torch.inference_mode():
            for i,ident in enumerate(ids):
                for variant,image,truth in factorial(rec[ident]):
                    if rcnn:
                        tensor=to_tensor(image).cuda();pr=model([tensor])[0];keep=nms(pr['boxes'],pr['scores'],.5)
                        boxes=pr['boxes'][keep].cpu().tolist();scores=pr['scores'][keep].cpu().tolist();classes=(pr['labels'][keep]-1).cpu().tolist()
                        resized=model.transform.resize(tensor,{'boxes':torch.empty((0,4),device='cuda')})[0].shape[-2:]
                    else:
                        arr=np.asarray(image)[:,:,::-1];pr=model.predict(arr,imgsz=1024,conf=.05,iou=.5,max_det=100,agnostic_nms=True,device='0',verbose=False)[0]
                        assert tuple(pr.orig_shape)==arr.shape[:2]
                        boxes=pr.boxes.xyxy.cpu().tolist();scores=pr.boxes.conf.cpu().tolist();classes=pr.boxes.cls.cpu().tolist();resized=None
                    candidates=[{'bbox':b,'confidence':float(c),'fdi':10*(int(cl)//8+1)+int(cl)%8+1} for b,c,cl in zip(boxes,scores,classes)]
                    entry={'id':ident,'variant':variant,'model':name,'canvas':[image.width,image.height],
                        'internal_resize_hw':list(resized) if resized is not None else None,'candidates':candidates,
                        'metrics':{str(c):audit(candidates,truth,c) for c in [.05,.25,.5,.75]}}
                    f.write(json.dumps(entry)+'\n');f.flush()
                if i%100==0:print(args.cohort,name,i,len(ids),'seconds',round(time.time()-start),flush=True)
        del model;torch.cuda.empty_cache()


if __name__=='__main__':main()
