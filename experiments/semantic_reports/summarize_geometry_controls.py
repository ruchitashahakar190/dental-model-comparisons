"""Case-paired seed, blind-prior and confidence-floor sensitivity summaries."""
import json
from collections import defaultdict
import numpy as np
from .geometry_config import L
from .analyze_geometry import bootstrap_difference
from .analyze_geometry_variants import enriched


def main():
    root=L/'results/geometry';output={};seeds={}
    for seed in [2026112952,2026112954,2026112955]:
        suffix='' if seed==2026112952 else f'_seed{seed}';cases={};local={}
        for condition in ['control','anisotropic']:
            file=root/f'hitl_geometry_{condition}_last{suffix}_predictions.jsonl'
            rows=list(map(json.loads,file.read_text().splitlines()))
            cases[condition]={(r['id'],r['variant']):enriched(r) for r in rows}
            by=defaultdict(list)
            for r in rows:by[r['variant']].append(enriched(r))
            local[condition]={v:{k:float(np.mean([r[k] for r in rr])) for k in rr[0]} for v,rr in by.items()}
        ids=sorted({i for i,v in cases['control']});a=cases['anisotropic'];c=cases['control']
        delta=[(c[i,'letterbox512']['numbered_recall']-c[i,'stretch512']['numbered_recall'])-
               (a[i,'letterbox512']['numbered_recall']-a[i,'stretch512']['numbered_recall']) for i in ids]
        local['gap_reduction']=bootstrap_difference(delta,np.zeros(len(delta)))
        local['native_change']=bootstrap_difference([a[i,'native']['numbered_recall'] for i in ids],[c[i,'native']['numbered_recall'] for i in ids])
        seeds[str(seed)]=local
    output['training_seeds']=seeds
    rows=list(map(json.loads,(root/'blind_control_cases.jsonl').read_text().splitlines()));blind={}
    for dataset in sorted({r['dataset'] for r in rows}):
        rr=[r for r in rows if r['dataset']==dataset]
        blind[dataset]=bootstrap_difference([r['top4']['model'] for r in rr],[r['top4']['source_prior_given_same_draft'] for r in rr])
    output['inventory_ranking_increment']=blind
    floors={}
    for name in ['enum_yolo11s_seed111','enum_yolov8s_seed122','enum_fasterrcnn_longside1024']:
        original={(r['id'],r['variant']):r for r in map(json.loads,(root/f'hitl_{name}_predictions.jsonl').read_text().splitlines())}
        low={(r['id'],r['variant']):r for r in map(json.loads,(root/f'hitl_{name}_lowfloor_predictions.jsonl').read_text().splitlines())}
        assert set(original)==set(low)
        differences=[key for key in original if original[key]['metrics']['0.25']!=low[key]['metrics']['0.25']]
        floors[name]={'renderings':len(original),'changed_operating_metrics':len(differences),'examples':differences[:20]}
    output['confidence_floor_operating_point_invariance']=floors
    b=json.loads((root/'batch_check.json').read_text());batch={}
    for name,rr in b['models'].items():
        batch[name]={}
        for variant in ['native','stretch512']:
            local=[r for r in rr if r['variant']==variant]
            delta=[r['mixed']['metrics']['correct_numbered_matches']-r['single']['metrics']['correct_numbered_matches'] for r in local]
            batch[name][variant]={'n':len(local),'mean_change_correct_numbered_matches':float(np.mean(delta)),
                'changed_case_counts':int(np.count_nonzero(delta)),'single_shapes':sorted({tuple(r['single_shape']) for r in local}),
                'mixed_shapes':sorted({tuple(r['mixed_shape']) for r in local})}
    output['batch_falsification']=batch
    (root/'control_sensitivities.json').write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':main()
