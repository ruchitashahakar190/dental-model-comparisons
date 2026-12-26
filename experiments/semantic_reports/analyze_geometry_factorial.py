"""Analyze the declared secondary factorial without reopening image pixels."""
import json
from collections import defaultdict
import numpy as np
from .geometry_config import D,L
from .analyze_geometry import bootstrap_difference
from .analyze_geometry_variants import enriched,official_metrics


def transform_truth(record,variant):
    if variant=='native':return record['truth']
    w,h=record['width'],record['height'];resolution=int(variant.split('_')[-1])
    if variant.startswith('preserve'):
        rw,rh=round(resolution*w/max(w,h)),round(resolution*h/max(w,h))
        px,py=(resolution-rw)//2,(resolution-rh)//2;factor=1024/resolution
        scale=np.array([rw/w,rh/h]*2)*factor;offset=np.array([px,py]*2)*factor
    else:scale=np.array([1024/w,1024/h]*2);offset=0
    return [{**t,'bbox':(np.array(t['bbox'])*scale+offset).tolist()} for t in record['truth']]


def main():
    result={};contrasts={};dimensions={}
    for cohort,prepared in [('dev','enumeration_prepared'),('hitl','hitl598/prepared')]:
        records={r['id']:r for r in json.loads((D/prepared/'records.json').read_text())}
        for file in sorted((L/'results/geometry').glob(f'factorial_{cohort}_*.jsonl')):
            groups=defaultdict(list);cases={}
            for line in file.open():
                row=json.loads(line);groups[row['variant']].append(row);cases[row['id'],row['variant']]=enriched(row)
            name=row['model'];ids=sorted({i for i,v in cases})
            assert all(len(rows)==len(ids) for rows in groups.values())
            for variant,rows in groups.items():
                truth={r['id']:transform_truth(records[r['id']],variant) for r in rows}
                mm=[enriched(r) for r in rows]
                values={k:float(np.mean([m[k] for m in mm])) for k in mm[0]}
                values.update(official_metrics({r['id']:r['candidates'] for r in rows},truth))
                key='|'.join([cohort,name,variant]);result[key]={'n':len(rows),'metrics':values}
                dimensions[key]={'canvas_wh':sorted({tuple(r['canvas']) for r in rows}),
                    'internal_resize_hw':sorted({tuple(r['internal_resize_hw']) for r in rows if r['internal_resize_hw']})}
            for better,worse in [('preserve_512','stretch_512'),('preserve_1024','stretch_1024'),
                ('preserve_1024','preserve_512'),('stretch_1024','stretch_512'),('native','preserve_1024')]:
                contrasts['|'.join([cohort,name,better+'-'+worse])]={k:bootstrap_difference(
                    [cases[i,better][k] for i in ids],[cases[i,worse][k] for i in ids])
                    for k in ['correct_numbered_matches','numbered_recall','spatial_recall']}
            delta=[(cases[i,'preserve_1024']['numbered_recall']-cases[i,'stretch_1024']['numbered_recall'])-
                   (cases[i,'preserve_512']['numbered_recall']-cases[i,'stretch_512']['numbered_recall']) for i in ids]
            contrasts['|'.join([cohort,name,'geometry_information_interaction'])]=bootstrap_difference(delta,np.zeros(len(delta)))
            print('Summarized factorial',cohort,name,len(ids),flush=True)
    out=L/'results/geometry/factorial_analysis.json'
    out.write_text(json.dumps({'status':'Secondary mechanistic follow-up; no primary-family inference',
        'groups':result,'paired_comparisons':contrasts,'observed_dimensions':dimensions},indent=2))


if __name__=='__main__':main()
