"""Paired cohort analysis and fixed-rule selection of aspect-sweep outputs."""
import argparse,json,math
from collections import defaultdict
import numpy as np
from .geometry_config import D,L
from .grounded_audit import box_ious


def bootstrap_difference(a,b,seed=2026112953,draws=10000):
    delta=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    rng=np.random.default_rng(seed)
    means=np.mean(delta[rng.integers(len(delta),size=(draws,len(delta)))],axis=1)
    return {'mean':float(delta.mean()),'ci95':np.quantile(means,[.025,.975]).tolist(),
            'cases_improved':int((delta>0).sum()),'cases_worsened':int((delta<0).sum()),'n':len(delta)}


def ap(predictions,truth,thresholds=(.5,)):
    """Class-aware, score-ranked101-point interpolated AP, max100 per image.

    This excludes COCO area bins and does not describe polygon segmentation.
    All available detections are retained above the frozen confidence floor.
    """
    classes=sorted({t['fdi'] for items in truth.values() for t in items});values=[]
    for threshold in thresholds:
        per_class=[]
        for cl in classes:
            reference={i:[t for t in items if t['fdi']==cl] for i,items in truth.items()}
            total=sum(len(v) for v in reference.values());used=set();tp=[];fp=[]
            detections=sorted([(c['confidence'],ident,j,c) for ident,items in predictions.items()
                              for j,c in enumerate(items) if c['fdi']==cl],key=lambda v:(-v[0],v[1],v[2]))
            for _,ident,_,c in detections:
                candidates=[j for j in range(len(reference[ident])) if (ident,j) not in used]
                overlaps=box_ious([c['bbox']],[t['bbox'] for t in reference[ident]])[0] if reference[ident] else []
                best=max(candidates,key=lambda j:overlaps[j]) if candidates else None
                ok=best is not None and overlaps[best]>=threshold
                if ok:used.add((ident,best))
                tp.append(ok);fp.append(not ok)
            t=np.cumsum(tp);f=np.cumsum(fp);rec=t/total;prec=t/np.maximum(t+f,1)
            per_class.append(float(np.mean([max(prec[rec>=r],default=0.) for r in np.linspace(0,1,101)])))
        values.append(float(np.mean(per_class)))
    return float(np.mean(values))


def select(rows,aspect_observed,power=2):
    return max(rows,key=lambda r:(r['scores'][str(power)],r['aspect'] is None,
        -abs(math.log((r['aspect'] or aspect_observed)/aspect_observed)),-(r['aspect'] or aspect_observed)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--cohort',choices=['dev','external'],required=True);a=p.parse_args()
    sources={}
    for dataset,path in [('DENTEX','enumeration_prepared'),('AKUDENTAL','akudental/prepared'),('UFBA425','ufba425/prepared'),('OPG250','opg250/prepared')]:
        sources[dataset]={r['id']:r for r in json.loads((D/path/'records.json').read_text())}
    output={};case_rows=[]
    for name in ['enum_yolo11s_seed111','enum_yolov8s_seed122']:
        file=L/'results/geometry'/f'sweep_{a.cohort}_{name}.jsonl'
        rows=list(map(json.loads,file.read_text().splitlines()));groups=defaultdict(list)
        for r in rows:groups[r['dataset'],r['condition'],r['id']].append(r)
        by_cohort=defaultdict(list)
        for (dataset,condition,ident),rr in groups.items():
            if len(rr)!=12:raise RuntimeError('Incomplete case')
            source=sources['DENTEX' if dataset=='DENTEX_dev' else dataset][ident]
            observed=1. if condition=='square' else source['width']/source['height']
            methods={'preserve':rr[0],'fixed_source_median':next(r for r in rr if r['aspect']==2.15235562),
                     'fixed_2':next(r for r in rr if r['aspect']==2.),
                     **{f'confidence_power{power}':select(rr,observed,power) for power in [1,2,3]},
                     'oracle_case_metric':max(rr,key=lambda r:(r['metrics']['0.25']['correct_numbered_matches'],
                        -r['metrics']['0.25']['correction_operations'],r['aspect'] is None))}
            row={'dataset':dataset,'condition':condition,'id':ident,'model':name,'methods':{m:{'aspect':r['aspect'],
                'metrics':r['metrics']['0.25']} for m,r in methods.items()}}
            case_rows.append(row);by_cohort[dataset,condition].append((ident,methods))
        for (dataset,condition),cases in by_cohort.items():
            entry={'n':len(cases),'methods':{},'paired_differences':{}}
            truth={ident:sources['DENTEX' if dataset=='DENTEX_dev' else dataset][ident]['truth'] for ident,_ in cases}
            if condition=='square':
                truth={ident:[{**t,'bbox':(np.array(t['bbox'])*np.array([512/sources['DENTEX'][ident]['width'],
                    512/sources['DENTEX'][ident]['height']]*2)).tolist()} for t in items] for ident,items in truth.items()}
            for method in cases[0][1]:
                selected=[rr[method] for _,rr in cases]
                metrics={k:float(np.mean([r['metrics']['0.25'][k] for r in selected])) for k in selected[0]['metrics']['0.25']}
                metrics['AP50']=ap({i:rr[method]['candidates'] for i,rr in cases},truth)
                entry['methods'][method]=metrics
                if method!='preserve':
                    entry['paired_differences'][method]={k:bootstrap_difference([r['metrics']['0.25'][k] for r in selected],
                        [rr['preserve']['metrics']['0.25'][k] for _,rr in cases])
                        for k in ['correct_numbered_matches','correction_operations','grounded_exact']}
            output[f'{dataset}_{condition}_{name}']=entry
            print(dataset,condition,name,json.dumps({m:{k:v[k] for k in ['correct_numbered_matches','correction_operations','AP50']}
                for m,v in entry['methods'].items()}),flush=True)
    (L/'results/geometry'/f'sweep_{a.cohort}_analysis.json').write_text(json.dumps(output,indent=2))
    (L/'results/geometry'/f'sweep_{a.cohort}_selected_cases.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in case_rows))


if __name__=='__main__':main()
