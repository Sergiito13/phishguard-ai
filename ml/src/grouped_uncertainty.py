"""Offline grouped split-conformal diagnostics for binary classifier scores.

No access to a model, data source, network, or filesystem. Callers must provide
disjoint authorised calibration and evaluation groups. This module is not a
production decision policy and cannot establish coverage under distribution shift.
"""
from dataclasses import dataclass
from math import ceil

import numpy as np


def _scores(values):
    array = np.asarray(values)
    if (array.ndim != 1 or not array.size or array.dtype.kind not in "iuf"
            or not np.isfinite(array).all() or ((array < 0) | (array > 1)).any()):
        raise ValueError("scores must be a non-empty finite vector in [0, 1]")
    return array.astype(np.float64, copy=False)


def _labels(values, length):
    array = np.asarray(values)
    if (array.shape != (length,) or array.dtype.kind not in "biu"
            or not np.isin(array, (0, 1)).all()):
        raise ValueError("labels must be a matching binary vector")
    return array.astype(np.int8, copy=False)


def _groups(values, length):
    array = np.asarray(values)
    if (array.shape != (length,) or array.dtype.kind not in "iu"
            or (array < 0).any()):
        raise ValueError("groups must be matching non-negative integer IDs")
    return array


@dataclass(frozen=True)
class GroupedConformalLimits:
    """In-memory calibration limits; positive infinity means no finite bound."""

    negative: float
    positive: float

    def __post_init__(self):
        for value in (self.negative, self.positive):
            if not (0 <= value <= 1 or value == float("inf")):
                raise ValueError("limits must be in [0, 1] or positive infinity")


def calibrate_grouped(labels, scores, groups, *, alpha):
    """Use one class-specific worst nonconformity score per calibration group.

    Both classes must be represented. For an insufficient finite-sample rank,
    return an unlimited bound for that class rather than pretending certainty.
    Group exchangeability is required for a marginal class/group guarantee.
    """
    p = _scores(scores)
    y = _labels(labels, len(p))
    g = _groups(groups, len(p))
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    limits = []
    for label in (0, 1):
        active = y == label
        if not active.any():
            raise ValueError("both calibration classes must be represented")
        _, index = np.unique(g[active], return_inverse=True)
        n = len(np.unique(index))
        nonconformity = p[active] if label == 0 else 1 - p[active]
        worst = np.full(n, -np.inf)
        np.maximum.at(worst, index, nonconformity)
        rank = ceil((n + 1) * (1 - alpha))
        limits.append(float(np.partition(worst, rank - 1)[rank - 1])
                      if rank <= n else float("inf"))
    return GroupedConformalLimits(*limits)


def prediction_sets(scores, limits):
    """Return membership flags, not verdicts or calibrated probabilities."""
    p = _scores(scores)
    if not isinstance(limits, GroupedConformalLimits):
        raise ValueError("expected grouped conformal limits")
    return np.column_stack((p <= limits.negative, 1 - p <= limits.positive))


def _coverage_by_group(groups, covered):
    if not len(groups):
        return {"covered": 0, "total": 0}
    _, index = np.unique(groups, return_inverse=True)
    total = int(index.max()) + 1
    missed = np.bincount(index, weights=(~covered).astype(int), minlength=total) > 0
    return {"covered": total - int(missed.sum()), "total": total}


def summarize_sets(labels, included, groups, *, baseline=None):
    """Aggregate set coverage and singleton correctness separately.

    Both an empty set and a two-label set are indeterminate. Neither is counted
    as a correct or incorrect singleton. A baseline, when supplied, stays a
    separate binary vector for comparison; its verdicts are not changed.
    """
    inc = np.asarray(included)
    if (inc.ndim != 2 or inc.shape[1] != 2 or not len(inc)
            or inc.dtype.kind != "b"):
        raise ValueError("sets must be a non-empty boolean matrix with two columns")
    y = _labels(labels, len(inc))
    g = _groups(groups, len(inc))
    original = _labels(baseline, len(inc)) if baseline is not None else None
    size = inc.sum(axis=1)
    singleton = size == 1
    predicted = inc[:, 1].astype(np.int8)
    covered = inc[np.arange(len(y)), y]
    correct = singleton & (predicted == y)
    wrong = singleton & (predicted != y)

    def report(mask):
        result = {
            "total": int(mask.sum()),
            "set_covered": int((mask & covered).sum()),
            "singleton_correct": int((mask & correct).sum()),
            "singleton_wrong": int((mask & wrong).sum()),
            "indeterminate": int((mask & ~singleton).sum()),
            "both": int((mask & (size == 2)).sum()),
            "empty": int((mask & (size == 0)).sum()),
            "groups": _coverage_by_group(g[mask], covered[mask]),
        }
        if original is not None:
            errors = original != y
            result["baseline_errors"] = int((mask & errors).sum())
            result["baseline_errors_among_indeterminate"] = int(
                (mask & errors & ~singleton).sum()
            )
        return result

    return {
        "all": report(np.ones(len(y), dtype=bool)),
        "negative": report(y == 0),
        "positive": report(y == 1),
    }
