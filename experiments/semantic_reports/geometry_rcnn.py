"""Architecture-diverse paired and fixed-normalization geometry replication."""
import argparse,json,time
import numpy as np
from PIL import Image
from .audit_experiment import D,L,M,frozen_cases
from .geometry_sweep import render
from .grounded_audit import audit


def main():
    import torch
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms.functional import to_tensor
    from torchvision.ops import nms
    p=argparse.ArgumentParser();p.add_argument('--longside1024',action='store_true')
    p.add_argument('--only-ufba',action='store_true');p.add_argument('--low-floor',action='store_true');args=p.parse_args()
    torch.set_num_threads(4)
    model=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=1024 if args.longside1024 else 800,max_size=1024 if args.longside1024 else 1600,
        box_score_thresh=.001 if args.low_floor else .05,box_nms_thresh=.5,box_detections_per_img=100)
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,33)
    model.load_state_dict(torch.load(M/'enum_fasterrcnn_seed144.pt',map_location='cpu',weights_only=False)['state_dict'])
    model.cuda().eval()
    pilot=[{**r,'dataset':'DENTEX_dev','stage':'pilot','aspect':None} for r in json.loads((D/'geometry_pilot/records.json').read_text())]
    external=[]
    for dataset,path in [('DENTEX','enumeration_prepared'),('AKUDENTAL','akudental/prepared'),('UFBA425','ufba425/prepared'),('OPG250','opg250/prepared')]:
        if args.only_ufba and dataset!='UFBA425':continue
        rec={r['id']:r for r in json.loads((D/path/'records.json').read_text())}
        for c in frozen_cases(dataset):
            if c['role']!='test':continue
            for aspect in [None,2.15235562]:
                external.append({**rec[c['id']],'dataset':dataset,'stage':'external','aspect':aspect,'variant':'preserve' if aspect is None else 'fixed_source_median'})
    suffix=('_longside1024' if args.longside1024 else '')+('_ufba' if args.only_ufba else '')+('_lowfloor' if args.low_floor else '')
    out=L/'results/geometry'/f'rcnn{suffix}_predictions.jsonl'
    if out.exists():raise RuntimeError('Refusing overwrite')
    rows=([] if args.only_ufba else pilot)+external;start=time.time()
    with out.open('w') as f,torch.inference_mode():
        for i,r in enumerate(rows):
            im=Image.open(r['image']).convert('RGB')
            if r['stage']=='external':im,(sx,sy)=render(im,r['aspect'])
            else:sx=sy=1.
            p=model([to_tensor(im).cuda()])[0];keep=nms(p['boxes'],p['scores'],.5)
            boxes=p['boxes'][keep].cpu().tolist();scores=p['scores'][keep].cpu().tolist();classes=(p['labels'][keep]-1).cpu().tolist()
            candidates=[{'bbox':(np.array(b)/np.array([sx,sy]*2)).tolist(),'confidence':float(c),'fdi':10*(int(cl)//8+1)+int(cl)%8+1}
                for b,c,cl in zip(boxes,scores,classes)]
            entry={k:r[k] for k in ['id','dataset','stage','aspect','variant']};entry.update({'candidates':candidates,
                'metrics':{str(c):audit(candidates,r['truth'],c) for c in [.05,.25,.5,.75]}})
            f.write(json.dumps(entry)+'\n');f.flush()
            if i%50==0:print(i,len(rows),'seconds',round(time.time()-start),flush=True)


if __name__=='__main__':main()
