"""Extract complete class evidence without changing frozen detector weights."""
from experiments.semantic_reports import geometry_config as _study_paths
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
os.environ.setdefault('YOLO_CONFIG_DIR',str(_study_paths.L / 'metadata/ultralytics'))
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import nms, ops


class FullScorePredictor(DetectionPredictor):
    def postprocess(self, preds, img, orig_imgs, **kwargs):
        raw = preds[0] if isinstance(preds,(list,tuple)) else preds
        assert raw.shape[1] == 36, raw.shape
        filtered, indices = nms.non_max_suppression(preds,self.args.conf,self.args.iou,
            self.args.classes,self.args.agnostic_nms,max_det=self.args.max_det,nc=32,return_idxs=True)
        if not isinstance(orig_imgs,list):
            orig_imgs=ops.convert_torch2numpy_batch(orig_imgs)[...,::-1]
        results=self.construct_results(filtered,img,orig_imgs,**kwargs)
        for i,(r,idx) in enumerate(zip(results,indices)):
            r.class_scores=raw[i,4:36,:][:,idx].T.detach().cpu().numpy()
            if len(idx):
                assert np.allclose(r.class_scores.max(axis=1),r.boxes.conf.cpu().numpy(),atol=1e-6)
                assert np.all(r.class_scores.argmax(axis=1)==r.boxes.cls.cpu().numpy())
        return results


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--name',required=True)
    parser.add_argument('--split',choices=['train','dev','calibration','test'],required=True)
    parser.add_argument('--prepared-data',type=Path,default=_study_paths.D / 'enumeration_prepared')
    parser.add_argument('--dataset-tag',default='enum'); parser.add_argument('--device',default='0')
    args=parser.parse_args(); torch.set_num_threads(4)
    l=_study_paths.L;m=_study_paths.M
    records={x['id']:x for x in json.loads((args.prepared_data/'records.json').read_text())}
    ids=json.loads((args.prepared_data/'splits.json').read_text())[args.split]
    out=l/'results/semantic_reports'/f'full_{args.dataset_tag}_{args.name}_{args.split}.jsonl'
    if out.exists():raise RuntimeError(f'Refusing overwrite: {out}')
    checkpoint=m/args.name/'best.pt';model=YOLO(checkpoint);start=time.time()
    with out.open('w') as f:
        for i,ident in enumerate(ids):
            with Image.open(records[ident]['image']) as im: image=np.array(im.convert('RGB'))[:,:,::-1]
            pred=model.predict(image,predictor=FullScorePredictor,imgsz=1024,conf=.05,iou=.5,
                agnostic_nms=True,max_det=100,device=args.device,verbose=False)[0]
            candidates=[]
            for box,cl,score,all_scores in zip(pred.boxes.xyxy.cpu().numpy(),pred.boxes.cls.cpu().numpy(),pred.boxes.conf.cpu().numpy(),pred.class_scores):
                cl=int(cl);candidates.append({'bbox':box.tolist(),'fdi':10*(cl//8+1)+cl%8+1,
                    'confidence':float(score),'class_scores':all_scores.tolist()})
            f.write(json.dumps({'id':ident,'candidates':candidates})+'\n');f.flush()
            if i%25==0:print(args.name,args.split,i,len(ids),flush=True)
    receipt={'path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
        'model_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'split_sha256':hashlib.sha256((args.prepared_data/'splits.json').read_bytes()).hexdigest(),
        'images':len(ids),'seconds':time.time()-start,'created':time.time(),
        'settings':{'imgsz':1024,'conf':.05,'iou':.5,'agnostic_nms':True,'max_det':100},
        'purpose':'Source development/fit evidence; fresh UFBA remains unpredicted'}
    (l/'metadata'/(out.stem+'_receipt.json')).write_text(json.dumps(receipt,indent=2))
