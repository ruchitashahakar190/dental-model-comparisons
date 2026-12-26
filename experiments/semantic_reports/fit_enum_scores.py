from experiments.semantic_reports import geometry_config as _study_paths
import argparse
import hashlib
import json
from pathlib import Path
import joblib
from experiments.semantic_reports.presence_scores import load_predictions, confidence_matrix, labels, fit_presence

D = _study_paths.D / 'enumeration_prepared'
L = _study_paths.L
M = _study_paths.M
p = argparse.ArgumentParser(); p.add_argument('--models', nargs='+', required=True); a = p.parse_args()
records = {r['id']: r for r in json.loads((D/'records.json').read_text())}
ids = json.loads((D/'splits.json').read_text())['dev']
predictions = [load_predictions(L/'results/semantic_reports'/f'{model}_dev.jsonl') for model in a.models]
confidences = confidence_matrix(ids, predictions)
model, summary, oof = fit_presence(confidences, labels(ids, records))
name = 'enum_presence_'+'_'.join(a.models)
out = M/(name+'.joblib')
if out.exists():
    raise RuntimeError('Refusing to overwrite fitted score model')
joblib.dump(model, out)
summary.update({'models': a.models, 'model_path': str(out), 'model_sha256': hashlib.sha256(out.read_bytes()).hexdigest()})
(L/'results/semantic_reports'/(name+'.json')).write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
