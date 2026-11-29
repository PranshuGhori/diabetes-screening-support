"""Metrics, threshold analysis, bootstrap intervals, subgroup metrics and explanations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score,
)

RANDOM_STATE = 42


def confusion_counts(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """All reported metrics for one set of predicted probabilities."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    y_pred = (proba >= threshold).astype(int)
    c = confusion_counts(y_true, y_pred)
    single_class_scores = np.unique(proba).size == 1
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": c["tn"] / (c["tn"] + c["fp"]) if (c["tn"] + c["fp"]) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": 0.5 if single_class_scores else roc_auc_score(y_true, proba),
        "average_precision": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        **c,
    }


def threshold_table(y_true, proba, thresholds) -> pd.DataFrame:
    """Precision, recall, error counts and screening workload at each threshold."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    rows = []
    for t in thresholds:
        y_pred = (proba >= t).astype(int)
        c = confusion_counts(y_true, y_pred)
        flagged = c["tp"] + c["fp"]
        rows.append({
            "threshold": round(float(t), 4),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "specificity": c["tn"] / (c["tn"] + c["fp"]),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
            "false_positives": c["fp"],
            "false_negatives": c["fn"],
            "flagged": flagged,
            "workload_share": flagged / len(y_true),
        })
    return pd.DataFrame(rows)


def select_threshold_for_recall(y_true, proba, target_recall: float = 0.80) -> float:
    """Highest threshold whose recall is still >= target_recall.

    Choosing the highest such threshold gives the best precision (smallest
    workload) among all thresholds that meet the sensitivity target.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pos_scores = np.sort(proba[y_true == 1])[::-1]
    k = int(np.ceil(target_recall * len(pos_scores)))
    return float(pos_scores[k - 1])


def bootstrap_ci(y_true, proba, threshold: float, n_boot: int = 1000,
                 seed: int = RANDOM_STATE, alpha: float = 0.05) -> pd.DataFrame:
    """Percentile bootstrap intervals for the headline test metrics."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    rng = np.random.default_rng(seed)
    keys = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity",
            "f1", "roc_auc", "average_precision", "brier"]
    draws = {k: [] for k in keys}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        m = classification_metrics(y_true[idx], proba[idx], threshold)
        for k in keys:
            draws[k].append(m[k])
    point = classification_metrics(y_true, proba, threshold)
    return pd.DataFrame({
        "metric": keys,
        "estimate": [point[k] for k in keys],
        "ci_lower": [np.quantile(draws[k], alpha / 2) for k in keys],
        "ci_upper": [np.quantile(draws[k], 1 - alpha / 2) for k in keys],
    })


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def subgroup_metrics(groups: pd.Series, y_true, proba, threshold: float,
                     min_n: int = 200, min_pos: int = 30) -> pd.DataFrame:
    """Per-group metrics at a fixed threshold.

    Groups below the minimum support (n < min_n or positives < min_pos) are
    kept in the table but their rate metrics are blanked and flagged.
    """
    df = pd.DataFrame({"group": np.asarray(groups), "y": np.asarray(y_true),
                       "pred": (np.asarray(proba) >= threshold).astype(int)})
    rows = []
    for g, part in df.groupby("group", sort=False, observed=True):
        c = confusion_counts(part["y"], part["pred"])
        n, pos, neg = len(part), int(part["y"].sum()), int((part["y"] == 0).sum())
        reliable = n >= min_n and pos >= min_pos
        row = {"group": g, "n": n, "positives": pos, "prevalence": pos / n,
               "flagged_share": part["pred"].mean(), "reliable": reliable}
        if reliable:
            lo, hi = wilson_interval(c["tp"], pos)
            row.update({
                "precision": c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else np.nan,
                "recall": c["tp"] / pos,
                "recall_ci": f"{lo:.2f}-{hi:.2f}",
                "false_positive_rate": c["fp"] / neg if neg else np.nan,
                "false_negative_rate": c["fn"] / pos,
            })
        else:
            row.update({"precision": np.nan, "recall": np.nan, "recall_ci": "insufficient support",
                        "false_positive_rate": np.nan, "false_negative_rate": np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Explanations for a fitted features -> preprocess -> model pipeline
# --------------------------------------------------------------------------
def transform_features(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply every pipeline step except the final model (and any sampler)."""
    Xt = X
    for name, step in pipeline.steps[:-1]:
        if name == "sampler":
            continue
        Xt = step.transform(Xt)
    return Xt


def local_contributions(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contributions to the model's log-odds, one row per input row.

    Logistic regression: coefficient x standardised value (exact).
    XGBoost: built-in TreeSHAP contributions (pred_contribs=True).
    Contributions describe the model, not causal effects.
    """
    model = pipeline.named_steps["model"]
    Xt = transform_features(pipeline, X)
    if hasattr(model, "coef_"):
        values = Xt.to_numpy() * model.coef_[0]
        return pd.DataFrame(values, columns=Xt.columns, index=X.index)
    if hasattr(model, "get_booster"):
        import xgboost as xgb
        contribs = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
        return pd.DataFrame(contribs[:, :-1], columns=Xt.columns, index=X.index)
    raise TypeError("local_contributions supports logistic regression and XGBoost only")
