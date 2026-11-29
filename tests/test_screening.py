"""Screening allocation arithmetic."""
import numpy as np
import pytest

from src.evaluation import classification_metrics, select_threshold_for_recall, subgroup_metrics
from src.screening import allocation_row, expected_captured, gains_curve, n_prioritized, random_row, screening_table

Y = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0, 0])
PERFECT = Y.astype(float)


def test_number_prioritized():
    assert n_prioritized(4000, 0.10) == 400
    assert n_prioritized(4000, 0.5) == 2000
    with pytest.raises(ValueError):
        n_prioritized(100, 1.5)


def test_perfect_ranking_captures_all_cases_first():
    row = allocation_row(Y, PERFECT, 0.30, "perfect")
    assert row["prioritized"] == 3 and row["cases_captured"] == 3
    assert row["share_of_cases_captured"] == 1.0 and row["precision"] == 1.0
    assert row["negatives_prioritized"] == 0
    assert row["lift_vs_random"] == pytest.approx(1 / 0.3)


def test_ties_are_resolved_in_expectation():
    score = np.array([2, 2, 2, 2, 1, 1, 1, 1, 1, 1])          # top group of 4 holds 2 positives
    assert expected_captured(Y, score, 2) == pytest.approx(1.0)
    assert expected_captured(Y, score, 4) == pytest.approx(2.0)
    assert expected_captured(Y, score, 7) == pytest.approx(2.0 + 3 * (1 / 6))


def test_random_baseline_has_lift_one():
    row = random_row(Y, 0.5)
    assert row["cases_captured"] == pytest.approx(1.5)
    assert row["lift_vs_random"] == pytest.approx(1.0)


def test_screening_table_shape_and_consistency():
    table = screening_table(Y, {"Model": PERFECT, "Other": -PERFECT}, capacities=[0.2, 0.5])
    assert len(table) == 6
    assert np.allclose(table.cases_captured + table.negatives_prioritized, table.prioritized)
    assert np.allclose(table.precision, table.cases_captured / table.prioritized)


def test_gains_curve_endpoints():
    curve = gains_curve(Y, PERFECT, points=11)
    assert curve.share_of_cases_captured.iloc[0] == 0 and curve.share_of_cases_captured.iloc[-1] == 1
    assert curve.share_of_cases_captured.is_monotonic_increasing


def test_classification_metrics_counts():
    m = classification_metrics([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], threshold=0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["recall"] == 0.5 and m["precision"] == 0.5 and m["specificity"] == 0.5


def test_threshold_for_recall():
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.5, 0.4, 0.3, 0.2, 0.05])
    t = select_threshold_for_recall(y, p, 0.80)
    assert t == 0.6
    assert classification_metrics(y, p, t)["recall"] == 0.8


def test_subgroup_metrics_flags_small_groups():
    groups = np.array(["a"] * 300 + ["b"] * 20)
    y = np.array(([1] * 40 + [0] * 260) + ([1] * 5 + [0] * 15))
    table = subgroup_metrics(groups, y, y.astype(float), 0.5, min_n=200, min_pos=30).set_index("group")
    assert bool(table.loc["a", "reliable"]) and table.loc["a", "recall"] == 1.0
    assert not bool(table.loc["b", "reliable"]) and np.isnan(table.loc["b", "recall"])
