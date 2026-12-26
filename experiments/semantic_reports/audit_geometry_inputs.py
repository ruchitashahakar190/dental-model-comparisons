"""Capture real backbone inputs and lossless IO no-op on four fixed cases."""
import hashlib,json,os
import numpy as np
from PIL import Image
from .geometry_config import D,L,M
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))


def main():
    import torch
    from ultralytics import YOLO
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms.functional import to_tensor
    from torchvision.ops import nms
    torch.set_num_threads(4);dest=D/'geometry_backbone_audit';dest.mkdir(exist_ok=True)
    originals={};rows=[]
    for path,split,rendered in [('enumeration_prepared','dev','geometry_pilot'),('hitl598/prepared','test','geometry_hitl')]:
        rec={r['id']:r for r in json.loads((D/path/'records.json').read_text())}
        ids=json.loads((D/path/'splits.json').read_text())[split][:2];originals.update({i:rec[i] for i in ids})
        rows += [r for r in json.loads((D/rendered/'records.json').read_text()) if r['id'] in ids]
    output=[]
    for name in ['enum_yolo11s_seed111','enum_yolov8s_seed122','rcnn_stock','rcnn_long1024','rcnn_long1600']:
        rcnn=name.startswith('rcnn');captured={}
        def capture(module,args):captured['tensor']=args[0].detach().cpu().numpy().copy()
        if rcnn:
            size=1024 if name.endswith('1024') else 1600
            model=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=800 if name=='rcnn_stock' else size,max_size=size,
                box_score_thresh=.05,box_nms_thresh=.5,box_detections_per_img=100)
            model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,33)
            model.load_state_dict(torch.load(M/'enum_fasterrcnn_seed144.pt',map_location='cpu',weights_only=False)['state_dict']);model.cuda().eval()
            hook=model.backbone.register_forward_pre_hook(capture)
        else:
            model=YOLO(M/name/'best.pt');hook=model.model.model[0].register_forward_pre_hook(capture)
        for row in rows:
            im=Image.open(row['image']).convert('RGB');w,h=im.size
            # Recover actual rendered content rectangle from the known box affine.
            original=originals[row['id']];b=np.array(original['truth'][0]['bbox']);q=np.array(row['truth'][0]['bbox'])
            sx=(q[2]-q[0])/(b[2]-b[0]);sy=(q[3]-q[1])/(b[3]-b[1]);px=q[0]-sx*b[0];py=q[1]-sy*b[1]
            bounds=np.array([px,py,px+sx*original['width'],py+sy*original['height']])
            def predict(image, model):
                if rcnn:
                    tensor=to_tensor(image).cuda()
                    with torch.inference_mode():pr=model([tensor])[0];keep=nms(pr['boxes'],pr['scores'],.5)
                    return np.concatenate([pr['boxes'][keep].cpu().numpy(),pr['scores'][keep,None].cpu().numpy(),pr['labels'][keep,None].cpu().numpy()],axis=1)
                pr=model.predict(np.asarray(image)[:,:,::-1],imgsz=1024,conf=.05,iou=.5,max_det=100,agnostic_nms=True,device='0',verbose=False)[0]
                return pr.boxes.data.cpu().numpy().copy()
            prediction=predict(im, model);tensor=captured['tensor'];shape=tensor.shape
            if rcnn:
                with torch.inference_mode():rh,rw=model.transform.resize(to_tensor(im).cuda(),{'boxes':torch.empty((0,4),device='cuda')})[0].shape[-2:]
                network_bounds=bounds*np.array([rw/w,rh/h]*2)
                internal='Torch bilinear, align_corners=False; normalized before resize; batch padding normalized zero'
            else:
                ratio=1024/max(w,h);rw,rh=round(w*ratio),round(h*ratio)
                left=round((shape[-1]-rw)/2-.1);top=round((shape[-2]-rh)/2-.1)
                network_bounds=bounds*np.array([rw/w,rh/h]*2)+np.array([left,top]*2)
                internal='OpenCV linear resize; rectangular stride padding value114; RGB /255'
            file=dest/f'{name}_{row["id"]}_{row["variant"]}.npz';np.savez_compressed(file,tensor=tensor)
            item={'model':name,'id':row['id'],'variant':row['variant'],'export_canvas_wh':[w,h],
                'backbone_tensor_nchw':list(shape),'pre_batch_resize_hw':[int(rh),int(rw)],
                'content_bounds_xyxy':network_bounds.tolist(),'tensor_sha256':hashlib.sha256(tensor.tobytes()).hexdigest(),
                'internal_steps':internal,'external_resize':'PIL bilinear; exact integer dimensions in rendering metadata'}
            if row['variant']=='native':
                noop=dest/(row['id']+'_lossless_noop.png');im.save(noop)
                reload=Image.open(noop).convert('RGB');assert np.array_equal(np.asarray(im),np.asarray(reload))
                again=predict(reload, model);assert prediction.shape==again.shape
                difference=float(np.max(np.abs(prediction-again))) if prediction.size else 0.
                assert np.allclose(prediction,again,atol=1e-5,rtol=1e-5),(name,row['id'],difference)
                item['lossless_noop_max_prediction_difference']=difference
                item['lossless_noop_tensor_identical']=bool(np.array_equal(tensor,captured['tensor']))
                assert item['lossless_noop_tensor_identical']
            output.append(item)
        hook.remove();del model;torch.cuda.empty_cache();print('Captured backbone inputs',name,flush=True)
    (L/'metadata/geometry_backbone_audit.json').write_text(json.dumps({'case_selection':'First two frozen source-dev and first two HITL IDs',
        'status':'Post-hoc computational validation; no model selection','captures':output},indent=2))


if __name__=='__main__':main()
