"""Load the original representative cohorts for the geometry comparisons."""
import gzip
import json
import numpy as np
from .geometry_config import D, L, M


def frozen_cases(dataset):
    import joblib
    from .presence_scores import load_predictions,confidence_matrix,predict_presence
    if dataset=='OPG250':prepared=D/'opg250/prepared';tag='opg250'
    elif dataset=='UFBA425':prepared=D/'ufba425/prepared';tag='ufba425'
    elif dataset=='AKUDENTAL':prepared=D/'akudental/prepared';tag='akudental'
    elif dataset=='DENTEX':prepared=D/'enumeration_prepared';tag=''
    else:raise ValueError(dataset)
    names=['enum_yolo11s_seed111','enum_yolov8s_seed122']
    model=joblib.load(M/('enum_presence_'+'_'.join(names)+'.joblib'))
    records={r['id']:r for r in json.loads((prepared/'records.json').read_text())}
    splits=json.loads((prepared/'splits.json').read_text());cases=[]
    # Existing primary representative lists are mandatory for old cohorts.
    original={}
    if dataset not in ['UFBA425','OPG250']:
        with gzip.open(L/'results/inventory/frozen_scores.jsonl.gz','rt') as f:
            original={c['id']:c for c in map(json.loads,f) if c['dataset']==dataset}
    for role in ['calibration','test']:
        ids=[i for i in splits[role] if not original or i in original]
        predictions=[load_predictions(L/'results/semantic_reports'/f'{tag+"_" if tag else ""}{n}_{role}.jsonl') for n in names]
        confidence=confidence_matrix(ids,predictions);p=predict_presence(model,confidence)
        for ident,prob,conf in zip(ids,p,confidence):
            truth=sorted({int(t['fdi']) for t in records[ident]['truth']})
            if original:
                assert np.allclose(prob,original[ident]['presence_probabilities'],atol=1e-14,rtol=0)
                assert truth==sorted(original[ident]['reference_fdis'])
            cases.append({'dataset':dataset,'id':ident,'role':role,'presence_probabilities':prob.tolist(),
                'detector_confidences':conf.tolist(),'reference_fdis':truth})
    return cases
