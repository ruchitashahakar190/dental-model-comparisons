"""Summarize all paired rendering experiments with independently checked AP."""
import argparse,contextlib,hashlib,io,json,re
from collections import defaultdict
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from .geometry_config import D,L
from .analyze_geometry import bootstrap_difference


def official_metrics(predictions,truth):
    ids={i:j+1 for j,i in enumerate(truth)};annotations=[];detections=[]
    classes=sorted({t['fdi'] for items in truth.values() for t in items})
    for ident,items in truth.items():
        for t in items:
            x,y,x2,y2=t['bbox'];annotations.append({'id':len(annotations)+1,'image_id':ids[ident],
                'category_id':t['fdi'],'bbox':[x,y,x2-x,y2-y],'area':(x2-x)*(y2-y),'iscrowd':0})
        for c in predictions[ident]:
            x,y,x2,y2=c['bbox'];detections.append({'image_id':ids[ident],'category_id':c['fdi'],
                'bbox':[x,y,x2-x,y2-y],'score':c['confidence']})
    if not detections:return {'AP50':0.,'AP50_95':0.}
    with contextlib.redirect_stdout(io.StringIO()):
        coco=COCO();coco.dataset={'images':[{'id':j} for j in ids.values()],
            'categories':[{'id':c,'name':str(c)} for c in classes],'annotations':annotations,'info':{}};coco.createIndex()
        result=coco.loadRes(detections);e=COCOeval(coco,result,'bbox');e.params.maxDets=[1,10,100];e.evaluate();e.accumulate()
    p=e.eval['precision'][:,:,:,0,-1];p50=p[0]
    return {'AP50':float(p50[p50>-1].mean()),'AP50_95':float(p[p>-1].mean())}


def enriched(row):
    m=dict(row['metrics']['0.25']);n=m['reference_instances'];d=m['detections']
    m.update(numbered_recall=m['correct_numbered_matches']/max(1,n),spatial_recall=m['spatial_matches']/max(1,n),
        numbered_precision=m['correct_numbered_matches']/max(1,d),grounded_f1=2*m['correct_numbered_matches']/max(1,n+d))
    return m


def sign_randomization(delta,draws=10000,seed=2026112953):
    d=np.asarray(delta,dtype=float);rng=np.random.default_rng(seed);observed=abs(d.mean())
    null=((rng.integers(2,size=(draws,len(d)))*2-1)*d).mean(1)
    return float((1+(np.abs(null)>=observed-1e-15).sum())/(draws+1))


def holm(values):
    order=sorted(range(len(values)),key=lambda j:values[j]);result=[0.]*len(values);running=0.
    for rank,j in enumerate(order):
        running=max(running,min(1.,(len(values)-rank)*values[j]));result[j]=running
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--fresh',action='store_true');args=p.parse_args()
    prepared=json.loads((D/('geometry_hitl' if args.fresh else 'geometry_pilot')/'records.json').read_text())
    truth_pilot={(r['id'],r['variant']):r['truth'] for r in prepared}
    sources={dataset:{r['id']:r for r in json.loads((D/path/'records.json').read_text())}
        for dataset,path in [('DENTEX','enumeration_prepared'),('AKUDENTAL','akudental/prepared'),('UFBA425','ufba425/prepared'),('OPG250','opg250/prepared')]}
    unique=set(json.loads((D/'hitl598/prepared/splits.json').read_text())['unique_class_test']) if args.fresh else set()
    result={};fresh_cases={}
    if args.fresh:files=sorted((L/'results/geometry').glob('hitl_*_predictions.jsonl'))
    else:files=[L/'results/geometry/pilot_predictions.jsonl']+sorted((L/'results/geometry').glob('rcnn*predictions.jsonl'))+sorted((L/'results/geometry').glob('training_*predictions.jsonl'))
    for file in files:
        cache=L/'results/geometry/analysis_cache'/file.name.replace('.jsonl','.json')
        cache.parent.mkdir(exist_ok=True)
        digest=hashlib.sha256(file.read_bytes()).hexdigest()
        cached=json.loads(cache.read_text()) if cache.exists() else {}
        rows=list(map(json.loads,file.read_text().splitlines()));groups=defaultdict(list)
        for r in rows:
            name=r.get('model',file.stem.replace('_predictions',''));stage=r.get('stage','fresh' if args.fresh else 'pilot');dataset=r.get('dataset','HITL588' if args.fresh else 'DENTEX_dev')
            groups[name,stage,dataset,r['variant'],'all'].append(r)
            if args.fresh and r['id'] in unique:groups[name,stage,dataset,r['variant'],'unique_class'].append(r)
            if args.fresh:fresh_cases.setdefault(name,{})[r['id'],r['variant']]=enriched(r)
        for key,rr in groups.items():
            name,stage,dataset,variant,stratum=key
            truth={r['id']:truth_pilot[r['id'],variant] if stage in ['pilot','fresh'] else sources[dataset][r['id']]['truth'] for r in rr}
            mm=[enriched(r) for r in rr];entry={'n':len(rr),'metrics':{k:float(np.mean([m[k] for m in mm])) for k in mm[0]}}
            cache_key='|'.join(key)
            ap=cached.get('AP',{}).get(cache_key) if cached.get('sha256')==digest else None
            entry['metrics'].update(ap if ap is not None else official_metrics({r['id']:r['candidates'] for r in rr},truth))
            result['|'.join(key)]=entry
        cache.write_text(json.dumps({'sha256':digest,'AP':{k:{m:v['metrics'][m] for m in ['AP50','AP50_95']}
            for k,v in result.items() if k in ['|'.join(key) for key in groups]}},indent=2))
        print('Summarized',file.name,len(rows),'renderings',flush=True)
    comparisons={}
    if args.fresh:
        all_ids=json.loads((D/'hitl598/prepared/splits.json').read_text())['test']
        for name,cases in fresh_cases.items():
            for stratum,ids in [('all',all_ids),('unique_class',sorted(unique))]:
                for better,worse in [('letterbox512','stretch512'),('restored512','stretch512'),('source_median512','stretch512'),
                                     ('restored512','letterbox512'),('source_median512','letterbox512')]:
                    contrasts={k:bootstrap_difference([cases[i,better][k] for i in ids],[cases[i,worse][k] for i in ids])
                        for k in ['correct_numbered_matches','numbered_recall','spatial_recall','correction_operations','grounded_exact']}
                    comparisons['|'.join([name,stratum,better+'-'+worse])]=contrasts
        ids=all_ids;control=fresh_cases['geometry_control_last'];aug=fresh_cases['geometry_anisotropic_last'];base=fresh_cases['enum_yolo11s_seed111']
        primary=[np.array([base[i,'letterbox512']['numbered_recall']-base[i,'stretch512']['numbered_recall'] for i in ids]),
                 np.array([base[i,'source_median512']['numbered_recall']-base[i,'stretch512']['numbered_recall'] for i in ids]),
                 np.array([(control[i,'letterbox512']['numbered_recall']-control[i,'stretch512']['numbered_recall'])-
                           (aug[i,'letterbox512']['numbered_recall']-aug[i,'stretch512']['numbered_recall']) for i in ids])]
        raw=[sign_randomization(v) for v in primary];adjusted=holm(raw)
        comparisons['primary_family']={name:{**bootstrap_difference(v,np.zeros(len(v))),
            'sign_randomization_p':pv,'Holm_p':adj} for name,v,pv,adj in zip(['geometry_effect','source_only_square_repair','augmentation_interaction'],primary,raw,adjusted)}
        comparisons['augmentation_native_change']=bootstrap_difference([aug[i,'native']['numbered_recall'] for i in ids],
            [control[i,'native']['numbered_recall'] for i in ids])
    out=L/'results/geometry'/('fresh_analysis.json' if args.fresh else 'variant_analysis.json')
    out.write_text(json.dumps({'groups':result,'paired_comparisons':comparisons},indent=2));print('Wrote',out,flush=True)


if __name__=='__main__':main()
