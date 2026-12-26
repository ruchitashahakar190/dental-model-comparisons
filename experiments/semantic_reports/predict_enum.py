"""Frozen FDI inference, independent of the report decoder and calibration."""
from experiments.semantic_reports import geometry_config as _study_paths
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
os.environ.setdefault('YOLO_CONFIG_DIR', str(_study_paths.L / 'metadata/ultralytics'))
import numpy as np
from PIL import Image
import torch

D = _study_paths.D / 'enumeration_prepared'
L = _study_paths.L
M = _study_paths.M
p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--split', choices=['dev', 'calibration', 'test'], required=True)
p.add_argument('--prepared-data', type=Path)
p.add_argument('--dataset-tag', default='')
p.add_argument('--device', default='0')
a = p.parse_args()
D = a.prepared_data or D
prefix = (a.dataset_tag+'_' if a.dataset_tag else '')+a.name
torch.set_num_threads(4)
records = {r['id']: r for r in json.loads((D/'records.json').read_text())}
ids = json.loads((D/'splits.json').read_text())[a.split]
is_rcnn = 'fasterrcnn' in a.name
if is_rcnn:
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms.functional import to_tensor
    from torchvision.ops import nms
    model_file = M/(a.name+'.pt')
    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
        min_size=800, max_size=1600, box_score_thresh=.05, box_nms_thresh=.5,
        box_detections_per_img=100)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 33)
    model.load_state_dict(torch.load(model_file, map_location='cpu', weights_only=False)['state_dict'])
    model.to('cpu' if a.device == 'cpu' else 'cuda:0').eval()
else:
    from ultralytics import YOLO
    model_file = M/a.name/'best.pt'
    model = YOLO(model_file)
out = L/'results/semantic_reports'/f'{prefix}_{a.split}.jsonl'
if out.exists():
    raise RuntimeError(f'Refusing to overwrite {out}')
start = time.time()
with out.open('w') as f:
    for i, name in enumerate(ids):
        with Image.open(records[name]['image']) as im:
            image = im.convert('RGB')
        if is_rcnn:
            with torch.no_grad():
                pred = model([to_tensor(image).to('cpu' if a.device == 'cpu' else 'cuda:0')])[0]
            keep = nms(pred['boxes'], pred['scores'], .5)
            boxes = pred['boxes'][keep].cpu().numpy()
            scores = pred['scores'][keep].cpu().numpy()
            classes = pred['labels'][keep].cpu().numpy()-1
        else:
            pred = model.predict(np.asarray(image)[:, :, ::-1], imgsz=1024,
                conf=.05, iou=.5, max_det=100, agnostic_nms=True, device=a.device, verbose=False)[0]
            boxes = pred.boxes.xyxy.cpu().numpy()
            scores = pred.boxes.conf.cpu().numpy()
            classes = pred.boxes.cls.cpu().numpy().astype(int)
        candidates = []
        for j, (box, score, cl) in enumerate(zip(boxes, scores, classes)):
            assert 0 <= int(cl) < 32
            fdi = 10*(int(cl)//8+1)+int(cl)%8+1
            candidates.append({'bbox': box.tolist(), 'class': 0, 'fdi': fdi,
                               'confidence': float(score), 'original_index': j})
        f.write(json.dumps({'id': name, 'candidates': candidates})+'\n')
        f.flush()
        if i % 25 == 0:
            print(a.name, a.split, i, len(ids), flush=True)
receipt = {'path': str(out), 'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
    'model_path': str(model_file), 'model_sha256': hashlib.sha256(model_file.read_bytes()).hexdigest(),
    'split': a.split, 'split_sha256': hashlib.sha256((D/'splits.json').read_bytes()).hexdigest(),
    'n_images': len(ids), 'confidence_floor': .05, 'class_agnostic_nms_iou': .5,
    'max_candidates': 100, 'condition': 'clean', 'prepared_data': str(D), 'dataset_tag': a.dataset_tag,
    'device': a.device, 'seconds': time.time()-start, 'created': time.time()}
(L/'metadata'/f'{prefix}_{a.split}_receipt.json').write_text(json.dumps(receipt, indent=2))
