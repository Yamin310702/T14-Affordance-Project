"""Fit conservative action gates on fit data; select only on selection data."""
import numpy as np
from metrics import LABELS, GRID, counts, score

LAMBDAS = [0, .002, .01, .05]
MIN_SUPPORT = 20


def predict(margin, foreground, thresholds):
    b = np.asarray(thresholds, dtype=float)
    if b.shape != (18,) or not np.isfinite(b).all() or np.any(b < 0):
        raise ValueError('Need 18 finite nonnegative thresholds.')
    return np.where(margin >= b[foreground], foreground, 18).astype(np.int64)


def evaluate(cache, thresholds):
    pr = predict(cache['margin'], cache['foreground'], thresholds)
    native = predict(cache['margin'], cache['foreground'], np.zeros(18))
    if not np.all((pr == 18) | (pr == native)):
        raise ValueError('Gate introduced or switched a foreground prediction.')
    per_object, alarms, fractions, support = [], [], [], []
    for start, end in zip(cache['offsets'][:-1], cache['offsets'][1:]):
        gt = cache['gt'][start:end]
        pred = pr[start:end]
        per_object.append(counts(gt, pred))
        pred_counts = np.bincount(pred, minlength=19)[:18]
        alarms.append(pred_counts > 0)
        fractions.append(pred_counts/len(pred))
        support.append(np.bincount(gt, minlength=19)[:18] > 0)
    ct = np.stack(per_object)
    alarms = np.stack(alarms)
    fractions = np.stack(fractions)
    negative = cache['negative']
    table = []
    total = ct.sum(0)
    for ci, label in enumerate(LABELS):
        mask = negative[:, ci]
        union = total[ci].sum()
        table.append({'action': label, 'tp': int(total[ci, 0]), 'fp': int(total[ci, 1]),
                      'fn': int(total[ci, 2]), 'iou': float(total[ci, 0]/union) if union else None,
                      'negative_objects': int(mask.sum()),
                      'any_alarm_rate': float(alarms[mask, ci].mean()) if mask.any() else None,
                      'mean_false_positive_point_fraction': float(fractions[mask, ci].mean()) if mask.any() else None})
    result = score(total)
    result.update(per_action=table,
                  macro_negative_object_any_alarm=float(np.mean([r['any_alarm_rate'] for r in table if r['any_alarm_rate'] is not None])),
                  macro_negative_object_fp_fraction=float(np.mean([r['mean_false_positive_point_fraction'] for r in table if r['mean_false_positive_point_fraction'] is not None])))
    return ct, result, alarms, fractions, np.stack(support)


def choose_candidate(rows):
    base = rows[0]
    if base['name'] != 'baseline':
        raise ValueError('First candidate must be baseline.')
    feasible = [r for r in rows[1:]
                if r['miou_18'] > base['miou_18']+1e-12
                and r['background_point_fpr'] < base['background_point_fpr']-1e-12]
    return min(feasible, key=lambda r: (-r['miou_18'], np.mean(r['thresholds']), r['name'])) if feasible else base


def fit_candidates(cache):
    # Each action's TP/FP/FN changes only when predictions of that action are removed.
    totals, global_rows = [], []
    positive = predicted = None
    for b in GRID:
        ct, result, alarms, _, support = evaluate(cache, [b]*18)
        totals.append(ct.sum(0))
        global_rows.append(dict(name=f'global_{b:g}', thresholds=[b]*18, **result))
        if b == 0:
            positive = support.sum(0)
            predicted = alarms.sum(0)
    global_rows[0]['name'] = 'baseline'
    global_best = choose_candidate(global_rows)
    candidates = [{'name': 'baseline', 'thresholds': [0.]*18},
                  {'name': 'fit_global', 'thresholds': list(global_best['thresholds'])}]
    totals = np.asarray(totals)
    unions = totals.sum(-1)
    iou = np.divide(totals[..., 0], unions, out=np.zeros_like(unions, dtype=float), where=unions > 0)
    eligible = (positive >= MIN_SUPPORT) & (predicted >= MIN_SUPPORT)
    for lam in LAMBDAS:
        utility = iou[:, :18] - lam*(np.asarray(GRID)[:, None]/2)**2
        vector = []
        for ci in range(18):
            best = np.flatnonzero(utility[:, ci] >= utility[:, ci].max()-1e-12)[0]
            vector.append(float(GRID[best]) if eligible[ci] else 0.)
        candidates.append({'name': f'action_lambda_{lam:g}', 'lambda': lam, 'thresholds': vector})
    return candidates, {'positive_objects': positive.tolist(), 'baseline_predicted_objects': predicted.tolist(),
                        'eligible_actions': eligible.tolist(), 'minimum_support': MIN_SUPPORT,
                        'fit_global_grid': global_rows}
