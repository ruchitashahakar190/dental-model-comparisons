"""Post-hoc falsification: mixed-shape batching versus individual inference."""
import json,os
import numpy as np
from PIL import Image
from .geometry_config import D,L,M
from .grounded_audit import audit
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))


def main():
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    ids=json.loads((D/'enumeration_prepared/splits.json').read_text())['dev'][:8]
    prepared={(r['id'],r['variant']):r for r in json.loads((D/'geometry_pilot/records.json').read_text())}
    records=[prepared[i,v] for i in ids for v in ['native','stretch512']]
    arrays=[np.asarray(Image.open(r['image']).convert('RGB'))[:,:,::-1] for r in records]
    output={'status':'Secondary falsification; all main inference uses batch size one','ids':ids,'models':{}}
    for name in ['enum_yolo11s_seed111','enum_yolov8s_seed122']:
        model=YOLO(M/name/'best.pt');kwargs=dict(imgsz=1024,conf=.05,iou=.5,max_det=100,agnostic_nms=True,device='0',verbose=False)
        singles=[model.predict(arr,**kwargs)[0] for arr in arrays]
        shapes_single=[list(model.predictor.pre_transform([arr])[0].shape) for arr in arrays]
        mixed=model.predict(arrays,batch=16,**kwargs)
        shapes_mixed=[list(im.shape) for im in model.predictor.pre_transform(arrays)]
        rows=[]
        for i,(r,a,b) in enumerate(zip(records,singles,mixed)):
            pair=[]
            for prediction in [a,b]:
                candidates=[{'bbox':box,'confidence':float(score),'fdi':10*(int(cl)//8+1)+int(cl)%8+1}
                    for box,score,cl in zip(prediction.boxes.xyxy.cpu().tolist(),prediction.boxes.conf.cpu().tolist(),prediction.boxes.cls.cpu().tolist())]
                pair.append({'candidates':candidates,'metrics':audit(candidates,r['truth'],.25)})
            rows.append({'id':r['id'],'variant':r['variant'],'single_shape':shapes_single[i],
                'mixed_shape':shapes_mixed[i],'single':pair[0],'mixed':pair[1]})
        output['models'][name]=rows
    (L/'results/geometry/batch_check.json').write_text(json.dumps(output,indent=2))
    print('Saved batch falsification',flush=True)


if __name__=='__main__':main()
