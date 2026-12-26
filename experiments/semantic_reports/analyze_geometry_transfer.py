"""Complete fixed-policy transfer matrix, using official COCO AP throughout."""
import json
from collections import defaultdict
import numpy as np
from .geometry_config import D,L
from .analyze_geometry import bootstrap_difference
from .analyze_geometry_variants import enriched,official_metrics


def main():
    root=L/'results/geometry';groups={};paired={}
    source={d:{r['id']:r for r in json.loads((D/p/'records.json').read_text())} for d,p in
        [('DENTEX','enumeration_prepared'),('AKUDENTAL','akudental/prepared'),('UFBA425','ufba425/prepared'),('OPG250','opg250/prepared')]}
    files=[(n,root/f'sweep_external_{n}.jsonl',False) for n in ['enum_yolo11s_seed111','enum_yolov8s_seed122']]
    files += [(n,root/f'{f}_predictions.jsonl',False) for n,f in [('rcnn_stock','rcnn'),('rcnn_long1024','rcnn_longside1024')]]
    files += [(n,root/f'sweep_external_{n}_ufba425_lowfloor.jsonl',True) for n in ['enum_yolo11s_seed111','enum_yolov8s_seed122']]
    files += [(n,root/f'{f}_ufba_lowfloor_predictions.jsonl',True) for n,f in [('rcnn_stock','rcnn'),('rcnn_long1024','rcnn_longside1024')]]
    for name,file,low in files:
        by=defaultdict(list)
        for row in map(json.loads,file.read_text().splitlines()):
            if row.get('dataset') not in source:continue
            if 'aspect' in row:
                if row['aspect'] not in [None,2.15235562]:continue
                variant='observed' if row['aspect'] is None else 'source_aspect'
            else:
                if row.get('stage')!='external':continue
                variant={'preserve':'observed','fixed_source_median':'source_aspect'}[row['variant']]
            by[row['dataset'],variant].append(row)
        for (dataset,variant),rows in by.items():
            metrics=[enriched(r) for r in rows];values={k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
            truth={r['id']:source[dataset][r['id']]['truth'] for r in rows}
            values.update(official_metrics({r['id']:r['candidates'] for r in rows},truth))
            groups['|'.join([dataset,name,variant,'lowfloor' if low else 'original'])]={'n':len(rows),'metrics':values}
        for dataset in sorted({d for d,v in by}):
            a={r['id']:enriched(r) for r in by[dataset,'source_aspect']};b={r['id']:enriched(r) for r in by[dataset,'observed']}
            assert set(a)==set(b);ids=sorted(a)
            paired['|'.join([dataset,name,'lowfloor' if low else 'original'])]={k:bootstrap_difference([a[i][k] for i in ids],[b[i][k] for i in ids])
                for k in ['correct_numbered_matches','numbered_recall','spatial_recall','grounded_f1']}
        print('Summarized transfer',name,low,flush=True)
    (root/'transfer_analysis.json').write_text(json.dumps({'groups':groups,'paired_source_minus_observed':paired},indent=2))


if __name__=='__main__':main()
