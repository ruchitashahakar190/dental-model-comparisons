"""No-external-resampling paired padding summary, including negative controls."""
import json
from collections import defaultdict
import numpy as np
from .geometry_config import L
from .analyze_geometry import bootstrap_difference
from .analyze_geometry_variants import enriched


def main():
    root=L/'results/geometry';groups={};comparisons={}
    for file in sorted(root.glob('native_padding_*.jsonl')):
        cohort=file.name.split('_')[2];rows=list(map(json.loads,file.read_text().splitlines()));model=rows[0]['model']
        native={r['id']:enriched(r) for r in map(json.loads,(root/f'factorial_{cohort}_{model}.jsonl').read_text().splitlines()) if r['variant']=='native'}
        by=defaultdict(dict)
        for r in rows:by[r['variant']][r['id']]=enriched(r)
        for variant,local in by.items():
            assert set(local)==set(native);ids=sorted(local)
            values={k:float(np.mean([m[k] for m in local.values()])) for k in next(iter(local.values()))}
            key='|'.join([cohort,model,variant]);groups[key]={'n':len(ids),'metrics':values}
            comparisons[key]={k:bootstrap_difference([local[i][k] for i in ids],[native[i][k] for i in ids])
                for k in ['correct_numbered_matches','numbered_recall','spatial_recall']}
    (root/'native_padding_analysis.json').write_text(json.dumps({'status':'Secondary no-external-resampling diagnostic',
        'groups':groups,'paired_padding_minus_native':comparisons},indent=2))


if __name__=='__main__':main()
