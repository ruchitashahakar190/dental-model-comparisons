"""Development-only learning of tooth-presence ranking probabilities."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FDIS = tuple(10*q+n for q in range(1, 5) for n in range(1, 9))


def load_predictions(path):
    return {x['id']: x['candidates'] for x in map(json.loads, Path(path).read_text().splitlines())}


def confidence_matrix(ids, predictions):
    a = np.zeros((len(ids), len(FDIS), len(predictions)))
    index = {fdi: j for j, fdi in enumerate(FDIS)}
    for i, ident in enumerate(ids):
        for m, model in enumerate(predictions):
            for c in model[ident]:
                j = index[c['fdi']]
                a[i, j, m] = max(a[i, j, m], c['confidence'])
    return a


def features(confidences):
    a = np.asarray(confidences)
    n, teeth, models = a.shape
    if teeth != 32:
        raise ValueError('Permanent tooth inventory required')
    clipped = np.clip(a, 1e-4, 1-1e-4)
    numeric = np.concatenate([a, np.log(clipped/(1-clipped)),
        a.mean(2, keepdims=True), a.std(2, keepdims=True),
        a.min(2, keepdims=True), a.max(2, keepdims=True)], axis=2)
    # Neighbour observations are features only; no logical absence is inferred.
    left = np.zeros_like(a); right = np.zeros_like(a)
    for j in range(32):
        if j % 8:
            left[:, j] = a[:, j-1]
        if j % 8 < 7:
            right[:, j] = a[:, j+1]
    fdi = np.broadcast_to(np.eye(32)[None], (n, 32, 32))
    return np.concatenate([numeric, left, right, fdi], axis=2).reshape(n*32, -1)


def labels(ids, records):
    return np.array([[int(fdi in {t['fdi'] for t in records[ident]['truth']}) for fdi in FDIS] for ident in ids])


def fit_presence(confidences, truth, seed=202611293):
    a, truth = np.asarray(confidences), np.asarray(truth)
    cv = list(KFold(5, shuffle=True, random_state=seed).split(a))
    summaries, predictions = [], {}
    for c in [.01, .1, 1., 10.]:
        oof = np.zeros_like(truth, dtype=float)
        for tr, va in cv:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=seed))
            model.fit(features(a[tr]), truth[tr].reshape(-1))
            oof[va] = model.predict_proba(features(a[va]))[:, 1].reshape(-1, 32)
        summaries.append({'C': c, 'case_grouped_oof_logloss': float(log_loss(truth.ravel(), oof.ravel())),
                          'case_grouped_oof_brier': float(brier_score_loss(truth.ravel(), oof.ravel()))})
        predictions[c] = oof
    chosen = min(summaries, key=lambda x: (x['case_grouped_oof_logloss'], x['C']))['C']
    model = make_pipeline(StandardScaler(), LogisticRegression(C=chosen, max_iter=2000, random_state=seed))
    model.fit(features(a), truth.ravel())
    return model, {'selected_C': chosen, 'cv': summaries, 'seed': seed,
                   'fitting_images': len(a), 'leaf_observations': int(truth.size),
                   'leaf_observations_are_not_independent_calibration_cases': True}, predictions[chosen]


def predict_presence(model, confidences):
    return model.predict_proba(features(confidences))[:, 1].reshape(len(confidences), 32)
