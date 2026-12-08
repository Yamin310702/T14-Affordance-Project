"""Audit full/partial action presence before false-alarm evaluation (E19 v2).

A pair contradicted by any partial annotation is unknown for the full-reference
negative test. It stays in localization evaluation and is excluded only from
negative-object alarm denominators, identically for all prompt conditions/splits.
"""
from collections import Counter
import numpy as np


def action_presence(labels, n_actions):
    values = np.asarray(labels).reshape(-1)
    if not np.isfinite(values).all() or np.any(values != np.floor(values)):
        raise ValueError('Annotations must be finite integer class labels.')
    values = values.astype(np.int64)
    if np.any((values < 0) | (values > n_actions)):
        raise ValueError('Unexpected annotation class encoding.')
    return np.bincount(values, minlength=n_actions+1)[:n_actions]


def audit_annotations(full_rows, partial_rows, labels):
    """Return full-presence, conflict masks, and a prediction-independent audit."""
    n = len(labels)
    full = {}
    categories = {}
    for row in full_rows:
        sid = str(row['shape_id'])
        if sid in full:
            raise ValueError('Duplicate full-shape object ID: '+sid)
        if list(row['affordance']) != list(labels):
            raise ValueError('Full-shape action names/order differ: '+sid)
        full[sid] = action_presence(row['data_info']['label'], n) > 0
        categories[sid] = str(row['semantic class'])
    partial_counts = {}
    for row in partial_rows:
        sid = str(row['shape_id'])
        if sid not in full:
            raise ValueError('Partial object has no full-shape reference: '+sid)
        if list(row['affordance']) != list(labels):
            raise ValueError('Partial-view action names/order differ: '+sid)
        partial_counts.setdefault(sid, np.zeros(n, dtype=np.int64))
        partial_counts[sid] += action_presence(row['data_info']['label'], n)
    if set(full) != set(partial_counts):
        raise ValueError('Full and partial object manifests differ.')
    conflicts = {}
    details = []
    for sid in sorted(full):
        conflicts[sid] = (~full[sid]) & (partial_counts[sid] > 0)
        for ci in np.flatnonzero(conflicts[sid]):
            details.append({'shape_id': sid, 'category': categories[sid],
                            'class_id': int(ci), 'action': labels[int(ci)],
                            'full_positive_points': 0,
                            'partial_positive_points': int(partial_counts[sid][ci]),
                            'handling': 'unknown; exclude only from negative-object alarm evaluation'})
    audit = {
        'protocol_version': 'E19_label_audit_v2',
        'object_count': len(full),
        'conflicting_object_count': len({r['shape_id'] for r in details}),
        'conflicting_object_action_pairs': len(details),
        'conflicts_by_action': dict(Counter(r['action'] for r in details)),
        'negative_objects_by_action': {label: sum(not full[sid][ci] and not conflicts[sid][ci]
                                                for sid in full) for ci, label in enumerate(labels)},
        'rule': 'full-reference absence is eligible only if no partial view contradicts it; contradictions are unknown',
        'localization_handling': 'retain all objects, points, labels, prompts and predictions unchanged',
        'scope': 'same label-only audit and exclusions for A/B/C and partial/full inputs'
    }
    return full, conflicts, details, audit


def is_negative(full_presence, conflicts, sid, ci):
    return not bool(full_presence[sid][ci]) and not bool(conflicts[sid][ci])
