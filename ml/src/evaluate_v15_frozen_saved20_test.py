"""PhishGuard V15: ONE read-only evaluation of the existing frozen 20-feature model.

No training, tuning, candidate labels, DNS, HTTP or model writes.
TEST may have been used historically; results are an internal benchmark, NOT
an independent proof of production fitness. No row scores/URLs are exported.

Usage:
  python ml/src/evaluate_v15_frozen_saved20_test.py --preflight
  python ml/src/evaluate_v15_frozen_saved20_test.py --evaluate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ML = Path(__file__).resolve().parents[1]
TEST = ML / 'data/splits/test.csv'
TRAIN = ML / 'data/splits/train.csv'
VALIDATION = ML / 'data/splits/validation.csv'
V13_LOCAL = ML / 'data/candidate_sources/v13/ealvaradob_labeled_claims.csv.gz'
MODEL = ML / 'models/hgb_baseline.joblib'
REPORTS = ML / 'reports'
LOCK = ML / 'data/candidate_sources/v15/final_test_started.json'
OUT = 'v15_saved20_final_test'
SOURCES = ('legitphish', 'phiusiil', 'phishbd', 'url_phish')
THRESHOLD = .5
MIN_PATH = 100

# Frozen operational research gates based on prior VALIDATION, not on TEST.
# Passing them does NOT authorize security-critical blocking or promotion.
GATES = {'macro_f1_min': .90, 'macro_recall_min': .93, 'macro_fpr_max': .09,
         'worst_recall_min': .90, 'worst_fpr_max': .22,
         'overall_benign_path_fpr_max': .20}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def destination_paths():
    return [REPORTS / f'{OUT}_by_source.csv', REPORTS / f'{OUT}_summary.csv',
            REPORTS / f'{OUT}_manifest.json']


def ensure_not_started():
    if LOCK.exists() or any(p.exists() or Path(str(p)+'.partial').exists() for p in destination_paths()):
        raise FileExistsError('V15 TEST evaluation already started or completed; do not repeat it')


def check_isolation(train: set[str], val: set[str], test: set[str], candidate: set[str]):
    if not all((train, val, test, candidate)):
        raise ValueError('Missing nonempty domain group inventory')
    collections = {'TRAIN':train, 'VALIDATION':val, 'TEST':test, 'V13':candidate}
    for first, a in collections.items():
        if '' in a:
            raise ValueError(f'Empty group key in {first}')
        for second, b in collections.items():
            if first < second and not a.isdisjoint(b):
                raise ValueError(f'Domain group leakage between {first} and {second}')


def checked_metrics(labels, scores, paths, threshold=THRESHOLD):
    y = np.asarray(labels)
    p = np.asarray(scores, dtype=float)
    length = np.asarray(paths, dtype=float)
    if (y.ndim != 1 or y.size == 0 or y.shape != p.shape or y.shape != length.shape
            or not set(np.unique(y)).issubset({0, 1}) or not np.isfinite(p).all()
            or not np.isfinite(length).all() or (p < 0).any() or (p > 1).any()
            or (length < 0).any() or threshold != THRESHOLD):
        raise ValueError('Invalid labels/scores/path length/threshold')
    y = y.astype(int)
    positive = p >= threshold
    tp = int(((y == 1) & positive).sum())
    tn = int(((y == 0) & ~positive).sum())
    fp = int(((y == 0) & positive).sum())
    fn = int(((y == 1) & ~positive).sum())
    if not (tp+fn and tn+fp):
        raise ValueError('Both classes required for meaningful source metrics')
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn)
    fpr = fp / (tn + fp)
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
    mask = (y == 0) & (length > 0)
    count = int(mask.sum())
    path_fp = int((positive & mask).sum())
    return {'n': len(y), 'benign': tn+fp, 'phish': tp+fn, 'tp':tp, 'tn':tn,
            'fp':fp, 'fn':fn, 'precision':precision, 'recall':recall, 'fpr':fpr,
            'f1':f1, 'benign_path_count':count, 'benign_path_fp':path_fp,
            'benign_path_fpr':path_fp/count if count >= MIN_PATH else None}


def by_source_rows(labels, scores, paths, memberships):
    if len(labels) != len(memberships):
        raise ValueError('Source memberships not aligned')
    parsed = []
    for s in memberships:
        if not isinstance(s, str):
            raise ValueError('Invalid source membership')
        parts = s.split('|')
        if not parts or len(set(parts)) != len(parts) or not set(parts).issubset(SOURCES):
            raise ValueError('Unexpected source membership')
        parsed.append(set(parts))
    rows = [{'source':'overall', **checked_metrics(labels, scores, paths)}]
    for source in SOURCES:
        sel = np.array([source in parts for parts in parsed], dtype=bool)
        rows.append({'source':source, **checked_metrics(
            np.asarray(labels)[sel], np.asarray(scores)[sel], np.asarray(paths)[sel])})
    return rows


def summary_and_gates(rows):
    if len(rows) != len(SOURCES)+1 or {r['source'] for r in rows} != {'overall', *SOURCES}:
        raise ValueError('Incomplete evaluation source grid')
    by = {r['source']:r for r in rows}
    src = [by[s] for s in SOURCES]
    overall = by['overall']
    summary = {
        'macro_f1':float(np.mean([r['f1'] for r in src])),
        'macro_recall':float(np.mean([r['recall'] for r in src])),
        'macro_fpr':float(np.mean([r['fpr'] for r in src])),
        'worst_source_recall':float(min(r['recall'] for r in src)),
        'worst_source_fpr':float(max(r['fpr'] for r in src)),
        'overall_f1':overall['f1'], 'overall_recall':overall['recall'],
        'overall_fpr':overall['fpr'],
        'overall_benign_path_count':overall['benign_path_count'],
        'overall_benign_path_fpr':overall['benign_path_fpr'],
        'source_groups':len(SOURCES),
    }
    passed = {
        'macro_f1_min': summary['macro_f1'] >= GATES['macro_f1_min'],
        'macro_recall_min': summary['macro_recall'] >= GATES['macro_recall_min'],
        'macro_fpr_max': summary['macro_fpr'] <= GATES['macro_fpr_max'],
        'worst_recall_min':summary['worst_source_recall'] >= GATES['worst_recall_min'],
        'worst_fpr_max':summary['worst_source_fpr'] <= GATES['worst_fpr_max'],
        'overall_benign_path_fpr_max': (
            summary['overall_benign_path_fpr'] is not None and
            summary['overall_benign_path_fpr'] <= GATES['overall_benign_path_fpr_max']),
    }
    summary['passes_internal_gates'] = bool(all(passed.values()))
    return summary, {k:bool(v) for k,v in passed.items()}


def read_groups(path: Path, compressed=False):
    if not path.is_file():
        raise FileNotFoundError(path)
    if compressed:
        frame = pd.read_csv(path, compression='gzip', usecols=['group_key'],
                            dtype={'group_key':'string'}, keep_default_na=False)
    else:
        frame = pd.read_csv(path, usecols=['group_key'],
                            dtype={'group_key':'string'}, keep_default_na=False)
    if frame.empty or frame['group_key'].isna().any() or frame['group_key'].eq('').any():
        raise ValueError(f'Bad domain-group metadata in {path.name}')
    return set(frame['group_key'].astype(str))


def preflight():
    ensure_not_started()
    for path in (TRAIN, VALIDATION, TEST, V13_LOCAL, MODEL):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        print(f'Present: {path.relative_to(ML) if path.is_relative_to(ML) else path} ({path.stat().st_size:,} bytes)')
    print('V15 PRE-FLIGHT PASSED. No TEST bytes or labels were opened.')
    print('Historical TEST non-use remains UNPROVEN; interpret the result as an internal benchmark.')
    print('Predeclared criteria:', GATES)


def evaluate():
    # Preflight does not open TEST; once the marker exists, any failure must be
    # reviewed before anyone attempts a restart.
    preflight()
    from extract_features import FEATURE_COLUMNS
    from predict_url import load_model
    from evaluate_model_candidates import score_model

    package = load_model()  # trusted project-owned joblib only
    if (list(package['feature_columns']) != list(FEATURE_COLUMNS)
            or len(FEATURE_COLUMNS) != 20 or float(package['threshold']) != THRESHOLD
            or package['calibrated'] is not False):
        raise ValueError('Saved 20-feature model has changed from frozen contract')
    # Marker created BEFORE reading TEST. Never silently rerun after partial failure.
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open('x', encoding='utf-8') as f:
        json.dump({'started_utc':datetime.now(timezone.utc).isoformat(),
                   'model_sha256':file_hash(MODEL),
                   'explicitly_not_proven_pristine_test': True}, f, indent=2)
    test = pd.read_csv(TEST, usecols=list({'label','sources','group_key', *FEATURE_COLUMNS}),
                       dtype={'sources':'string','group_key':'string'}, keep_default_na=False)
    if test.empty or not test['label'].isin([0,1]).all() or set(test['label']) != {0,1}:
        raise ValueError('TEST labels invalid or missing a class')
    if test['group_key'].isna().any() or test['group_key'].eq('').any():
        raise ValueError('TEST contains missing domain-group keys')
    x = test[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('TEST contains non-finite features')
    train_groups = read_groups(TRAIN)
    val_groups = read_groups(VALIDATION)
    candidate_groups = read_groups(V13_LOCAL, compressed=True)
    test_groups = set(test['group_key'].astype(str))
    check_isolation(train_groups, val_groups, test_groups, candidate_groups)
    scores = score_model(package['model'], x)
    rows = by_source_rows(test['label'].to_numpy(dtype=int), scores,
                          test['path_length'].to_numpy(dtype=float),
                          list(test['sources'].astype(str)))
    summary, decisions = summary_and_gates(rows)
    print('\nPHISHGUARD V15 — FROZEN SAVED 20-FEATURE MODEL ON TEST')
    for row in rows:
        print(f"{row['source']:<12} n={row['n']:>7} F1={row['f1']:.4f} "
              f"Recall={row['recall']:.4f} FPR={row['fpr']:.4f} "
              f"benign_path_n={row['benign_path_count']} "
              f"benign_path_FPR={row['benign_path_fpr']}")
    print('Internal gates:', decisions)
    print('Pass (not production approval):', bool(all(decisions.values())))
    manifest = {
        'kind':'phishguard_v15_internal_saved20_test_once',
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'model_sha256':file_hash(MODEL),
        'test_sha256':file_hash(TEST),
        'test_rows':len(test), 'test_domain_groups':len(test_groups),
        'train_test_val_candidate_groups_disjoint':True,
        'predeclared_internal_thresholds':GATES, 'decisions':decisions,
        'passes_internal_gates':bool(all(decisions.values())),
        'test_historical_unused_status':'unverified',
        'labels_independently_verified':False,
        'production_promotion_authorized':False,
        'no_model_trained_or_saved':True,
        'no_network_requests':True,
        'warning':'Internal historical TEST metrics only; source labels and TEST pristine status not independently proven. Do not tune against TEST.'
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    paths = destination_paths()
    partials = [Path(str(p)+'.partial') for p in paths]
    try:
        for p, records in ((partials[0], rows), (partials[1], [summary])):
            with p.open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader(); writer.writerows(records)
        partials[2].write_text(json.dumps(manifest, indent=2, allow_nan=False, ensure_ascii=False), encoding='utf-8')
        for p,final in zip(partials,paths):
            p.replace(final)
    finally:
        for p in partials:
            p.unlink(missing_ok=True)
    print('Report files:', *(str(p) for p in paths), sep='\n - ')
    print('No models changed, URLs exported, or network calls. TEST must not be used for tuning.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight', action='store_true')
    group.add_argument('--evaluate', action='store_true')
    args = parser.parse_args(argv)
    if args.preflight:
        preflight()
    else:
        evaluate()


if __name__ == '__main__':
    main()
