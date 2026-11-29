"""Model factories, imbalance treatments, cross-validation and tuning helpers."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .preprocessing import RANDOM_STATE, FeatureEngineer, build_preprocessor

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
IMBALANCE_OPTIONS = ["none", "class_weight", "undersample", "oversample"]

SCORING = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
    "neg_brier": "neg_brier_score",
}


def make_cv(n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def make_estimator(name: str, class_weighted: bool = False, pos_weight: float = 1.0, **params):
    """Return an untrained estimator with sensible defaults.

    class_weighted=True uses class_weight='balanced' (scikit-learn models) or
    scale_pos_weight=pos_weight (XGBoost; pos_weight = negatives / positives).
    """
    cw = "balanced" if class_weighted else None
    if name == "Dummy (majority class)":
        return DummyClassifier(strategy="most_frequent")
    if name == "Logistic Regression":
        return LogisticRegression(**{"C": 1.0, "max_iter": 2000, "class_weight": cw,
                                     "random_state": RANDOM_STATE, **params})
    if name == "Decision Tree":
        return DecisionTreeClassifier(**{"class_weight": cw, "random_state": RANDOM_STATE, **params})
    if name == "Random Forest":
        return RandomForestClassifier(**{"n_estimators": 200, "class_weight": cw, "n_jobs": 1,
                                         "random_state": RANDOM_STATE, **params})
    if name == "XGBoost":
        return XGBClassifier(**{"n_estimators": 200, "learning_rate": 0.1, "max_depth": 4,
                                "tree_method": "hist", "eval_metric": "logloss", "n_jobs": 1,
                                "scale_pos_weight": pos_weight if class_weighted else 1.0,
                                "random_state": RANDOM_STATE, **params})
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name: str, imbalance: str = "none", pos_weight: float = 1.0,
                   add_engineered: bool = False, log_bmi: bool = False, **params) -> Pipeline:
    """features -> preprocess -> (optional sampler) -> model.

    The sampler is an imbalanced-learn step: it runs only during fit, so
    validation folds and the test set are never resampled.
    """
    if imbalance not in IMBALANCE_OPTIONS:
        raise ValueError(f"imbalance must be one of {IMBALANCE_OPTIONS}")
    scale = name == "Logistic Regression"
    steps = [
        ("features", FeatureEngineer(add_engineered=add_engineered, log_bmi=log_bmi)),
        ("preprocess", build_preprocessor(scale=scale, add_engineered=add_engineered)),
    ]
    if imbalance == "undersample":
        steps.append(("sampler", RandomUnderSampler(random_state=RANDOM_STATE)))
    elif imbalance == "oversample":
        steps.append(("sampler", RandomOverSampler(random_state=RANDOM_STATE)))
    steps.append(("model", make_estimator(name, class_weighted=imbalance == "class_weight",
                                          pos_weight=pos_weight, **params)))
    return Pipeline(steps)


def cv_evaluate(pipeline, X, y, cv=None, groups=None, n_jobs: int = -1,
                return_folds: bool = False) -> dict:
    """Five-fold CV; returns mean train/validation scores and mean fit time.

    With return_folds=True the per-fold validation average precision is added
    under 'fold_ap' so two configurations can be compared fold by fold.
    """
    cv = cv or make_cv()
    res = cross_validate(pipeline, X, y, cv=cv, groups=groups, scoring=SCORING,
                         return_train_score=True, n_jobs=n_jobs)
    out = {"fit_time_s": res["fit_time"].mean()}
    for metric in SCORING:
        sign = -1 if metric.startswith("neg_") else 1
        label = metric.replace("neg_", "")
        out[f"train_{label}"] = sign * res[f"train_{metric}"].mean()
        out[f"cv_{label}"] = sign * res[f"test_{metric}"].mean()
        out[f"cv_{label}_std"] = res[f"test_{metric}"].std()
    if return_folds:
        out["fold_ap"] = res["test_average_precision"]
    return out


def paired_difference(fold_a, fold_b) -> tuple[float, float]:
    """Mean and standard error of the fold-by-fold difference a - b."""
    d = np.asarray(fold_a) - np.asarray(fold_b)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


# Deliberately small search spaces: 25 candidates x 5 folds per model.
PARAM_SPACES = {
    "Logistic Regression": {
        "model__C": loguniform(1e-3, 1e2),
    },
    "Decision Tree": {
        "model__max_depth": randint(3, 13),
        "model__min_samples_leaf": randint(20, 301),
        "model__min_samples_split": randint(2, 201),
        "model__criterion": ["gini", "entropy"],
    },
    "Random Forest": {
        "model__n_estimators": [200, 300, 400],
        "model__max_depth": [6, 8, 10, 12, None],
        "model__min_samples_leaf": randint(5, 61),
        "model__max_features": ["sqrt", 0.3, 0.5],
    },
    "XGBoost": {
        "model__n_estimators": randint(100, 601),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": randint(1, 21),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(0.1, 20),
    },
}


def tune_pipeline(pipeline, name: str, X, y, n_iter: int = 25, cv=None, n_jobs: int = -1):
    """RandomizedSearchCV optimising average precision. Returns (search, seconds)."""
    search = RandomizedSearchCV(
        pipeline, PARAM_SPACES[name], n_iter=n_iter, scoring="average_precision",
        cv=cv or make_cv(), random_state=RANDOM_STATE, n_jobs=n_jobs, refit=True,
    )
    start = time.perf_counter()
    search.fit(X, y)
    return search, time.perf_counter() - start


def clean_params(params: dict) -> dict:
    """Strip the 'model__' prefix and convert numpy scalars for display / JSON."""
    out = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating, float)):
            v = round(float(v), 5)
        out[k.replace("model__", "")] = v
    return out


def results_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).round(4)
