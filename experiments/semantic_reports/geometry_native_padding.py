"""No external resampling: native-resolution square padding diagnostics."""
import json,os,time
import numpy as np
from PIL import Image
from .geometry_config import D,L,M
from .grounded_audit import audit
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))


def main():
    import torch
    from ultralytics import YOLO
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms.functional import to_tensor
    from torchvision.ops import nms
    torch.set_num_threads(4)
    names=['enum_yolo11s_seed111','enum_yolov8s_seed122','rcnn_stock','rcnn_long1024','rcnn_long1600']
    for cohort,path,split in [('dev','enumeration_prepared','dev'),('hitl','hitl598/prepared','test')]:
        records={r['id']:r for r in json.loads((D/path/'records.json').read_text())}
        ids=json.loads((D/path/'splits.json').read_text())[split]
        for name in names:
            rcnn=name.startswith('rcnn');start=time.time()
            if rcnn:
                size=1024 if name.endswith('1024') else 1600
                model=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=800 if name=='rcnn_stock' else size,
                    max_size=size,box_score_thresh=.05,box_nms_thresh=.5,box_detections_per_img=100)
                model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,33)
                model.load_state_dict(torch.load(M/'enum_fasterrcnn_seed144.pt',map_location='cpu',weights_only=False)['state_dict']);model.cuda().eval()
            else:model=YOLO(M/name/'best.pt')
            out=L/'results/geometry'/f'native_padding_{cohort}_{name}.jsonl'
            if out.exists():raise RuntimeError('Refusing overwrite')
            with out.open('w') as f,torch.inference_mode():
                for j,ident in enumerate(ids):
                    r=records[ident];im=Image.open(r['image']).convert('RGB');w,h=im.size;s=max(w,h);px,py=(s-w)//2,(s-h)//2
                    truth=[{**t,'bbox':(np.array(t['bbox'])+np.array([px,py]*2)).tolist()} for t in r['truth']]
                    for variant,color in [('black',[0.,0.,0.]),('mean',[.485,.456,.406])]:
                        if rcnn:
                            tensor=torch.tensor(color,device='cuda')[:,None,None].expand(3,s,s).clone()
                            tensor[:,py:py+h,px:px+w]=to_tensor(im).cuda()
                            pr=model([tensor])[0];keep=nms(pr['boxes'],pr['scores'],.5)
                            boxes=pr['boxes'][keep].cpu().tolist();scores=pr['scores'][keep].cpu().tolist();classes=(pr['labels'][keep]-1).cpu().tolist()
                        else:
                            canvas=Image.new('RGB',(s,s),tuple(round(x*255) for x in color));canvas.paste(im,(px,py))
                            pr=model.predict(np.asarray(canvas)[:,:,::-1],imgsz=1024,conf=.05,iou=.5,max_det=100,agnostic_nms=True,device='0',verbose=False)[0]
                            boxes=pr.boxes.xyxy.cpu().tolist();scores=pr.boxes.conf.cpu().tolist();classes=pr.boxes.cls.cpu().tolist()
                        candidates=[{'bbox':b,'confidence':float(c),'fdi':10*(int(cl)//8+1)+int(cl)%8+1} for b,c,cl in zip(boxes,scores,classes)]
                        f.write(json.dumps({'id':ident,'model':name,'variant':variant,'canvas':[s,s],'offset':[px,py],
                            'candidates':candidates,'metrics':{str(c):audit(candidates,truth,c) for c in [.05,.25,.5,.75]}})+'\n');f.flush()
                    if j%100==0:print(cohort,name,j,len(ids),'seconds',round(time.time()-start),flush=True)
            del model;torch.cuda.empty_cache()


if __name__=='__main__':main()
