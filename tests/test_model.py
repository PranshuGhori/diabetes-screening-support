"""Saved model artifact: loading, inference, and agreement with the reported results."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from src.evaluation import classification_metrics, local_contributions
from src.preprocessing import PREDICTORS, TARGET, sha256_of
from src.screening import screening_table

MODELS, REPORTS = ROOT / "models", ROOT / "reports"


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODELS / "best_model.joblib")


@pytest.fixture(scope="module")
def meta():
    return json.loads((MODELS / "model_metadata.json").read_text())


def test_artifact_loads_and_scores(model, split):
    _, X_test, _, _ = split
    proba = model.predict_proba(X_test)
    assert proba.shape == (4000, 2)
    assert np.all((proba >= 0) & (proba <= 1)) and np.allclose(proba.sum(axis=1), 1)


def test_single_record_inference(model):
    person = pd.DataFrame([dict.fromkeys(PREDICTORS, 0.0) | {"BMI": 27.0, "GenHlth": 3.0, "Age": 9.0, "Education": 4.0, "Income": 6.0}])
    low = model.predict_proba(person)[0, 1]
    high = model.predict_proba(person.assign(HighBP=1.0, HighChol=1.0, BMI=40.0, GenHlth=5.0))[0, 1]
    assert 0 <= low < high <= 1


def test_model_trained_on_the_submitted_dataset(meta):
    assert meta["dataset_sha256"] == sha256_of(ROOT / "data" / "processed" / "diabetes_sample_20000.csv")
    assert meta["training_rows"] == 16_000 and meta["test_rows"] == 4_000
    assert meta["predictors"] == PREDICTORS and "Diabetes_012" not in meta["predictors"]


def test_saved_predictions_match_the_model(model, split):
    _, X_test, _, y_test = split
    saved = pd.read_csv(REPORTS / "tables" / "test_predictions.csv")
    assert np.allclose(saved["score"], model.predict_proba(X_test)[:, 1], atol=1e-6)
    assert (saved[TARGET].to_numpy() == y_test.to_numpy()).all()


def test_reported_metrics_match_recomputation(model, meta, split):
    _, X_test, _, y_test = split
    m = classification_metrics(y_test, model.predict_proba(X_test)[:, 1], meta["threshold"])
    table = pd.read_csv(REPORTS / "model_metrics.csv")
    row = table[table.model.str.endswith("(selected)")].iloc[0]
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]:
        assert m[key] == pytest.approx(row[f"test_{key}"], abs=1e-6)
        assert m[key] == pytest.approx(meta["test_metrics_at_threshold"][key], abs=1e-6)
    assert {k: m[k] for k in ["tn", "fp", "fn", "tp"]} == meta["confusion_matrix_at_threshold"]


def test_reported_screening_table_matches_recomputation(model, split):
    _, X_test, _, y_test = split
    strategies = {"Model": model.predict_proba(X_test)[:, 1], "Age-based": X_test["Age"].to_numpy(), "BMI-based": X_test["BMI"].to_numpy()}
    fresh = screening_table(y_test, strategies)
    saved = pd.read_csv(REPORTS / "tables" / "screening_simulation.csv")
    assert np.allclose(fresh["cases_captured"], saved["cases_captured"], atol=1e-6)


def test_local_contributions_sum_to_log_odds(model, split):
    _, X_test, _, _ = split
    pipeline = model if hasattr(model, "named_steps") else model.calibrated_classifiers_[0].estimator
    rows = X_test.iloc[:50]
    contrib = local_contributions(pipeline, rows)
    p = pipeline.predict_proba(rows)[:, 1]
    spread = (np.log(p / (1 - p)) - contrib.sum(axis=1).to_numpy())
    assert np.allclose(spread, spread[0], atol=1e-3)          # contributions + a constant bias = log-odds
