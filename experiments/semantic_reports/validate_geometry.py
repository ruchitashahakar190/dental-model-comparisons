"""Independent endpoint/coordinate validation against COCO evaluation."""
import contextlib,io,json
import numpy as np
from .audit_experiment import D,L
from .grounded_audit import audit,box_ious
from .analyze_geometry import ap


def coco_ap(predictions,truth,thresholds):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids={i:j+1 for j,i in enumerate(truth)};annotations=[];detections=[]
    classes=sorted({t['fdi'] for items in truth.values() for t in items})
    for ident,items in truth.items():
        for t in items:
            x,y,x2,y2=t['bbox'];annotations.append({'id':len(annotations)+1,'image_id':ids[ident],
                'category_id':t['fdi'],'bbox':[x,y,x2-x,y2-y],'area':(x2-x)*(y2-y),'iscrowd':0})
        for c in predictions[ident]:
            x,y,x2,y2=c['bbox'];detections.append({'image_id':ids[ident],'category_id':c['fdi'],
                'bbox':[x,y,x2-x,y2-y],'score':c['confidence']})
    with contextlib.redirect_stdout(io.StringIO()):
        coco=COCO();coco.dataset={'images':[{'id':j} for j in ids.values()],
            'categories':[{'id':c,'name':str(c)} for c in classes],'annotations':annotations,'info':{}};coco.createIndex()
        result=coco.loadRes(detections);e=COCOeval(coco,result,'bbox');e.params.iouThrs=np.array(thresholds)
        e.params.maxDets=[1,10,100];e.evaluate();e.accumulate()
    values=e.eval['precision'][:,:,:,0,-1];return float(values[values>-1].mean())


def main():
    rng=np.random.default_rng(2026112957);truth={};predictions={}
    # Multi-instance same-class examples, duplicates, class errors and empty
    # images prevent a trivial perfect-prediction comparison from hiding bugs.
    for i in range(20):
        ident=str(i);truth[ident]=[];predictions[ident]=[]
        for j in range(int(rng.integers(0,8))):
            xy=rng.uniform(0,300,size=2);wh=rng.uniform(10,90,size=2);b=np.r_[xy,xy+wh];cl=int(rng.integers(11,15))
            truth[ident].append({'bbox':b.tolist(),'fdi':cl})
            if rng.random()<.8:
                pb=b+rng.normal(0,3,size=4)
                predictions[ident].append({'bbox':pb.tolist(),'fdi':cl if rng.random()<.85 else 11,'confidence':float(rng.uniform(.05,1))})
        for j in range(3):
            xy=rng.uniform(0,300,size=2);wh=rng.uniform(10,90,size=2)
            predictions[ident].append({'bbox':np.r_[xy,xy+wh].tolist(),'fdi':int(rng.integers(11,15)),'confidence':float(rng.uniform(.05,1))})
    comparisons=[]
    for thresholds in [[.5],list(np.linspace(.5,.95,10))]:
        ours=ap(predictions,truth,thresholds);official=coco_ap(predictions,truth,thresholds)
        assert abs(ours-official)<1e-12,(ours,official)
        comparisons.append({'IoU_thresholds':thresholds,'custom':ours,'pycocotools':official})
    rows=json.loads((D/'geometry_pilot/records.json').read_text());boxes=0
    for r in rows:
        original=np.array([t['bbox'] for t in r['truth']]);perfect=[{**t,'confidence':1.} for t in r['truth']]
        assert audit(perfect,r['truth'],.25)['grounded_exact']
        for sx,sy in [(1.,1.),(.2,.8),(2.,.3)]:
            forward=original*np.array([sx,sy]*2)+np.array([4,17]*2)
            assert np.allclose(box_ious(original,original),box_ious(forward,forward),atol=1e-10)
            assert np.allclose((forward-np.array([4,17]*2))/np.array([sx,sy]*2),original,atol=1e-9)
        boxes+=len(original)
    report={'AP_independent_comparisons':comparisons,'paired_renderings':len(rows),'reference_boxes_checked':boxes,
        'perfect_prediction_endpoint':True,'diagonal_affine_IoU_invariance':True,'coordinate_round_trips':True}
    (L/'metadata/geometry_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
