"""Screening resource-allocation simulation.

A department can screen only a fixed share of people. Each strategy ranks
people by a priority score and screens from the top. Ties are common for
simple rules (age has 13 levels), so tied groups at the cut-off are resolved
analytically: the expected number of cases captured assumes people within a
tied group are chosen at random. That makes every figure deterministic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CAPACITIES = [0.10, 0.20, 0.30, 0.50]


def n_prioritized(n_total: int, capacity: float) -> int:
    if not 0 <= capacity <= 1:
        raise ValueError("capacity must be between 0 and 1")
    return int(round(n_total * capacity))


def expected_captured(y_true, score, k: int) -> float:
    """Expected positives among the top-k by score, with random tie-breaking."""
    df = pd.DataFrame({"y": np.asarray(y_true), "score": np.asarray(score)})
    groups = (df.groupby("score")["y"].agg(["size", "sum"]).sort_index(ascending=False))
    captured, remaining = 0.0, k
    for size, positives in groups.itertuples(index=False):
        if remaining <= 0:
            break
        take = min(size, remaining)
        captured += positives * take / size
        remaining -= take
    return float(captured)


def allocation_row(y_true, score, capacity: float, strategy: str) -> dict:
    y_true = np.asarray(y_true)
    n, total_pos = len(y_true), int(y_true.sum())
    k = n_prioritized(n, capacity)
    captured = expected_captured(y_true, score, k)
    base_rate = total_pos / n
    precision = captured / k if k else np.nan
    return {
        "strategy": strategy,
        "capacity": capacity,
        "prioritized": k,
        "cases_captured": captured,
        "share_of_cases_captured": captured / total_pos if total_pos else np.nan,
        "precision": precision,
        "negatives_prioritized": k - captured,
        "lift_vs_random": precision / base_rate if base_rate else np.nan,
    }


def random_row(y_true, capacity: float) -> dict:
    """Analytical expectation for random selection (lift is exactly 1)."""
    y_true = np.asarray(y_true)
    return allocation_row(y_true, np.zeros(len(y_true)), capacity, "Random selection")


def screening_table(y_true, strategies: dict, capacities=CAPACITIES) -> pd.DataFrame:
    """strategies maps a strategy name to a priority-score array (higher = screen first)."""
    rows = []
    for cap in capacities:
        for name, score in strategies.items():
            rows.append(allocation_row(y_true, score, cap, name))
        rows.append(random_row(y_true, cap))
    return pd.DataFrame(rows)


def gains_curve(y_true, score, points: int = 101) -> pd.DataFrame:
    """Share of cases captured and lift at each screening capacity from 0 to 100%."""
    y_true = np.asarray(y_true)
    n, total_pos = len(y_true), y_true.sum()
    rows = []
    for cap in np.linspace(0, 1, points):
        k = n_prioritized(n, cap)
        captured = expected_captured(y_true, score, k) if k else 0.0
        share = captured / total_pos
        rows.append({"capacity": cap, "share_of_cases_captured": share,
                     "lift": share / cap if cap > 0 else np.nan})
    return pd.DataFrame(rows)


def random_simulation(y_true, capacity: float, n_sims: int = 2000, seed: int = 42) -> dict:
    """Seeded Monte-Carlo check of the analytical random baseline."""
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    k = n_prioritized(len(y_true), capacity)
    captured = np.array([y_true[rng.choice(len(y_true), k, replace=False)].sum() for _ in range(n_sims)])
    return {"capacity": capacity, "mean_captured": captured.mean(),
            "p2.5": np.quantile(captured, 0.025), "p97.5": np.quantile(captured, 0.975)}
