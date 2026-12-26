"""Exploratory image-blind controls, with priors estimated only on source train."""
import gzip
import json
from pathlib import Path
import numpy as np
from .audit_experiment import frozen_cases, D, L
from .grounded_audit import audit
from .presence_scores import FDIS, load_predictions


def inventory(predicted, truth):
    p=np.array([f in predicted for f in FDIS]);y=np.array([f in truth for f in FDIS])
    tp=int((p&y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum());tn=int((~p&~y).sum())
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'exact':bool(np.array_equal(p,y)),
            'f1':2*tp/max(1,2*tp+fp+fn),'hamming_errors':int((p!=y).sum()),
            'absent_f1':2*tn/max(1,2*tn+fp+fn)}


def main():
    dest=L/'results/geometry';dest.mkdir(exist_ok=True)
    records={r['id']:r for r in json.loads((D/'enumeration_prepared/records.json').read_text())}
    train=json.loads((D/'enumeration_prepared/splits.json').read_text())['train']
    labels=np.array([[f in {t['fdi'] for t in records[i]['truth']} for f in FDIS] for i in train])
    frequency=labels.mean(0);template={}
    for f in FDIS:
        boxes=[np.array(t['bbox'])/np.array([r['width'],r['height']]*2)
               for i in train for r in [records[i]] for t in r['truth'] if t['fdi']==f]
        template[f]=np.median(boxes,axis=0)
    names=['enum_yolo11s_seed111','enum_yolov8s_seed122']
    donors={n:load_predictions(L/'results/semantic_reports'/f'full_enum_{n}_train.jsonl') for n in names}
    rng=np.random.default_rng(2026112951);rows=[];summary={}
    for dataset,prepared,tag in [('DENTEX','enumeration_prepared',''),('AKUDENTAL','akudental/prepared','akudental_'),
                                  ('UFBA425','ufba425/prepared','ufba425_'),('OPG250','opg250/prepared','opg250_')]:
        rec={r['id']:r for r in json.loads((D/prepared/'records.json').read_text())}
        cases=[c for c in frozen_cases(dataset) if c['role']=='test']
        predictions={n:load_predictions(L/'results/semantic_reports'/f'{tag}{n}_test.jsonl') for n in names}
        for case in cases:
            ident=case['id'];r=rec[ident];truth=set(case['reference_fdis']);p=np.array(case['presence_probabilities'])
            donor=train[int(rng.integers(len(train)))];dr=records[donor]
            methods={'prior_inventory':set(np.array(FDIS)[frequency>=.5]),
                     'learned_presence':set(np.array(FDIS)[p>=.5])}
            spatial={}
            template_candidates=[{'fdi':f,'confidence':float(frequency[j]),
                'bbox':(template[f]*np.array([r['width'],r['height']]*2)).tolist()} for j,f in enumerate(FDIS)]
            spatial['blind_anatomical_template']=audit(template_candidates,r['truth'],.25)
            for name in names:
                methods[name]=set(c['fdi'] for c in predictions[name][ident] if c['confidence']>=.25)
                spatial[name]=audit(predictions[name][ident],r['truth'],.25)
                swap=[{**c,'bbox':(np.array(c['bbox'])/np.array([dr['width'],dr['height']]*2)*np.array([r['width'],r['height']]*2)).tolist()}
                      for c in donors[name][donor]]
                methods['swapped_'+name]=set(c['fdi'] for c in swap if c['confidence']>=.25)
                spatial['swapped_'+name]=audit(swap,r['truth'],.25)
            eligible=[j for j in range(32) if p[j]<=.98]
            rank_model=sorted(eligible,key=lambda j:(-p[j],j))[:4]
            rank_blind=sorted(eligible,key=lambda j:(-frequency[j],j))[:4]
            top4={'model':sum(FDIS[j] in truth for j in rank_model),
                  'source_prior_given_same_draft':sum(FDIS[j] in truth for j in rank_blind),
                  'uniform_expectation_given_same_draft':min(4,len(eligible))*sum(FDIS[j] in truth for j in eligible)/max(1,len(eligible))}
            rows.append({'dataset':dataset,'id':ident,'donor':donor,'inventory':{n:inventory(v,truth) for n,v in methods.items()},
                         'grounded':spatial,'top4':top4})
        local=[a for a in rows if a['dataset']==dataset]
        summary[dataset]={'n':len(local)}
        for domain in ['inventory','grounded']:
            summary[dataset][domain]={n:{k:float(np.mean([a[domain][n][k] for a in local])) for k in local[0][domain][n]}
                                      for n in local[0][domain]}
        summary[dataset]['top4']={k:float(np.mean([a['top4'][k] for a in local])) for k in local[0]['top4']}
        print(dataset,json.dumps(summary[dataset]),flush=True)
    (dest/'blind_control_cases.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (dest/'blind_control_summary.json').write_text(json.dumps({'status':'Exploratory after observed cohort outcomes; no target-fit prior',
        'training_cases':len(train),'seed':2026112951,'source_frequencies':dict(zip(FDIS,frequency.tolist())),
        'summary':summary},indent=2))


if __name__=='__main__':main()
