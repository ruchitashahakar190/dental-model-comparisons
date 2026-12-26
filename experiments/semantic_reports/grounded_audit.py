"""Identity-independent spatial matching for grounded tooth-numbering audits."""
from experiments.semantic_reports import geometry_config as _study_paths
import numpy as np
from scipy.optimize import linear_sum_assignment


def box_ious(a, b):
    a, b = np.asarray(a, dtype=float).reshape(-1,4), np.asarray(b, dtype=float).reshape(-1,4)
    inter = np.maximum(0, np.minimum(a[:,None,2:], b[None,:,2:])-np.maximum(a[:,None,:2], b[None,:,:2])).prod(axis=2)
    area_a = np.maximum(0,a[:,2:]-a[:,:2]).prod(axis=1)
    area_b = np.maximum(0,b[:,2:]-b[:,:2]).prod(axis=1)
    return inter/np.maximum(area_a[:,None]+area_b[None,:]-inter,1e-12)


def grounded_matching(candidates, truth, threshold=.5):
    """Max cardinality, then max IoU, without using predicted/reference FDI.

    Assignment records define an annotation-based endpoint. A relabel is not
    also counted as a deletion plus insertion. IoU is a declared evaluation
    criterion, not a clinical validation of box placement.
    """
    overlaps = box_ious([x['bbox'] for x in candidates], [x['bbox'] for x in truth])
    if not overlaps.size:
        return []
    valid = overlaps >= threshold
    reward = valid*(min(overlaps.shape)+1+overlaps)
    ri, ci = linear_sum_assignment(reward, maximize=True)
    return [(int(i),int(j),float(overlaps[i,j])) for i,j in zip(ri,ci) if valid[i,j]]


def audit(candidates, truth, confidence=.5, threshold=.5):
    candidates = [x for x in candidates if x['confidence'] >= confidence]
    matching = grounded_matching(candidates, truth, threshold)
    wrong = sum(candidates[i]['fdi'] != truth[j]['fdi'] for i,j,_ in matching)
    deletes, inserts = len(candidates)-len(matching), len(truth)-len(matching)
    presence_exact = {x['fdi'] for x in candidates} == {x['fdi'] for x in truth}
    return {'detections':len(candidates), 'reference_instances':len(truth),
        'spatial_matches':len(matching), 'correct_numbered_matches':len(matching)-wrong,
        'relabels':wrong, 'deletions':deletes, 'insertions':inserts,
        'presence_exact':presence_exact, 'grounded_exact':wrong+deletes+inserts==0,
        'correction_operations':wrong+deletes+inserts}


if __name__ == '__main__':
    import json
    from pathlib import Path
    from .presence_scores import load_predictions
    d=_study_paths.D / 'enumeration_prepared'
    l=_study_paths.L
    records={x['id']:x for x in json.loads((d/'records.json').read_text())}
    ids=json.loads((d/'splits.json').read_text())['dev']; output={}
    for name in ['enum_yolo11s_seed111','enum_yolov8s_seed122','enum_fasterrcnn_seed144']:
        predictions=load_predictions(l/'results/semantic_reports'/f'{name}_dev.jsonl')
        for conf in [.05,.25,.5,.75,.9]:
            rows=[audit(predictions[i],records[i]['truth'],conf) for i in ids]
            output[name+f'_conf{conf}']={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    (l/'results/omission_review/development_grounded_audit.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))
