"""Synthetic grouped uncertainty checks; no classifier, corpus, or artifacts."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grouped_uncertainty import (  # noqa: E402
    GroupedConformalLimits,
    calibrate_grouped,
    prediction_sets,
    summarize_sets,
)


def test_finite_rank_uses_group_maximum():
    y = np.repeat([0, 1], 21)
    p = np.r_[np.full(20, .1), .7, np.full(20, .9), .3]
    groups = np.r_[np.arange(20), 0, np.arange(20, 40), 20]
    limits = calibrate_grouped(y, p, groups, alpha=.05)
    assert limits.negative == pytest.approx(.7)
    assert limits.positive == pytest.approx(.7)


def test_insufficient_groups_produce_unlimited_sets():
    limits = calibrate_grouped([0, 1], [.1, .9], [0, 1], alpha=.05)
    assert limits == GroupedConformalLimits(float("inf"), float("inf"))
    assert prediction_sets([0., .5, 1.], limits).all()


def test_singletons_both_and_empty_are_separate():
    included = np.array([[True, False], [False, True], [True, True],
                         [False, False], [True, False]])
    result = summarize_sets([0, 1, 0, 1, 1], included, [0, 1, 2, 3, 4],
                            baseline=[0, 0, 1, 1, 0])["all"]
    assert result["total"] == 5
    assert result["set_covered"] == 3
    assert result["singleton_correct"] == 2
    assert result["singleton_wrong"] == 1
    assert result["indeterminate"] == 2
    assert result["both"] == result["empty"] == 1
    assert result["baseline_errors"] == 3
    assert result["baseline_errors_among_indeterminate"] == 1
    assert result["singleton_correct"] + result["singleton_wrong"] + result["indeterminate"] == 5


def test_group_coverage_requires_every_member():
    r = summarize_sets([0, 0, 1], np.array([[True, False], [False, True], [True, True]]),
                       [7, 7, 9])
    assert r["all"]["groups"] == {"covered": 1, "total": 2}
    assert r["negative"]["groups"] == {"covered": 0, "total": 1}
    assert r["positive"]["groups"] == {"covered": 1, "total": 1}


def test_membership_includes_boundaries():
    assert prediction_sets([.25, .75], GroupedConformalLimits(.25, .25)).tolist() == [
        [True, False], [False, True]
    ]


@pytest.mark.parametrize("scores", [[], [float("nan")], [float("inf")], [-1], [1.01], [[.5]], ["0.5"]])
def test_bad_scores_rejected(scores):
    with pytest.raises(ValueError):
        prediction_sets(scores, GroupedConformalLimits(.5, .5))


@pytest.mark.parametrize("alpha", [0, 1, -.1, float("nan")])
def test_bad_alpha_rejected(alpha):
    with pytest.raises(ValueError):
        calibrate_grouped([0, 1], [.1, .9], [0, 1], alpha=alpha)


def test_invalid_group_or_label_rejected():
    with pytest.raises(ValueError):
        calibrate_grouped([0, 1], [.1, .9], [-1, 0], alpha=.1)
    with pytest.raises(ValueError):
        calibrate_grouped([0, 2], [.1, .9], [0, 1], alpha=.1)
    with pytest.raises(ValueError):
        calibrate_grouped([0, 0], [.1, .2], [0, 1], alpha=.1)
    with pytest.raises(ValueError):
        summarize_sets([1], [[0, 1]], [0])


def test_absent_evaluation_class_has_zero_counts():
    result = summarize_sets([0], np.array([[True, False]]), [3])
    assert result["positive"]["total"] == 0
    assert result["positive"]["groups"] == {"covered": 0, "total": 0}
