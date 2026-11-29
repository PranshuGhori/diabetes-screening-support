"""Train/test split, leakage prevention and preprocessing consistency."""
import numpy as np
import pandas as pd

from src.preprocessing import (ENGINEERED_FEATURES, NUMERIC_FEATURES, ORDINAL_FEATURES, PREDICTORS, TARGET,
                               FeatureEngineer)
from src.training import build_pipeline


def test_split_sizes_and_stratification(split):
    X_train, X_test, y_train, y_test = split
    assert len(X_train) == 16_000 and len(X_test) == 4_000
    assert abs(y_train.mean() - y_test.mean()) < 0.001
    assert set(X_train.index).isdisjoint(X_test.index)


def test_model_inputs_exclude_targets(split):
    X_train, X_test, _, _ = split
    for X in (X_train, X_test):
        assert list(X.columns) == PREDICTORS
        assert TARGET not in X.columns and "Diabetes_012" not in X.columns


def test_split_is_reproducible(sample, split):
    from src.preprocessing import split_data
    again = split_data(sample)
    assert again[0].index.equals(split[0].index) and again[1].index.equals(split[1].index)


def test_scaler_is_fitted_on_training_data_only(sample, split):
    X_train, _, y_train, _ = split
    pipe = build_pipeline("Logistic Regression").fit(X_train, y_train)
    scaler = pipe.named_steps["preprocess"].named_transformers_["scaled"]
    cols = NUMERIC_FEATURES + ORDINAL_FEATURES
    assert np.allclose(scaler.mean_, X_train[cols].mean().to_numpy())
    assert not np.allclose(scaler.mean_, sample[cols].mean().to_numpy())     # differs from full-sample statistics


def test_resampling_happens_only_during_fit(split):
    X_train, X_test, y_train, _ = split
    pipe = build_pipeline("Logistic Regression", imbalance="undersample").fit(X_train, y_train)
    n_seen = pipe.named_steps["model"].n_features_in_
    assert pipe.predict_proba(X_test).shape == (len(X_test), 2)             # test rows are never dropped or duplicated
    assert n_seen == 21
    resampled_X, resampled_y = pipe.named_steps["sampler"].fit_resample(X_train, y_train)
    assert resampled_y.mean() == 0.5 and len(resampled_X) == 2 * int(y_train.sum())


def test_feature_engineering_is_stateless_and_row_independent(split):
    X_train, X_test, _, _ = split
    fe = FeatureEngineer(add_engineered=True).fit(X_train)
    batch = fe.transform(X_test)
    single = fe.transform(X_test.iloc[[7]])
    pd.testing.assert_frame_equal(batch.iloc[[7]], single)
    assert list(batch.columns) == PREDICTORS + ENGINEERED_FEATURES
    row = batch.iloc[0]
    assert row["Age_x_BMI"] == row["Age"] * row["BMI"]
    assert row["ComorbidityCount"] == row[["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack"]].sum()


def test_feature_engineering_does_not_modify_input(split):
    _, X_test, _, _ = split
    before = X_test.copy()
    FeatureEngineer(add_engineered=True, log_bmi=True).fit(X_test).transform(X_test)
    pd.testing.assert_frame_equal(X_test, before)


def test_pipeline_predictions_do_not_depend_on_batch(split):
    X_train, X_test, y_train, _ = split
    pipe = build_pipeline("XGBoost", add_engineered=True, n_estimators=30).fit(X_train, y_train)
    full = pipe.predict_proba(X_test)[:, 1]
    part = pipe.predict_proba(X_test.iloc[100:110])[:, 1]
    assert np.allclose(full[100:110], part, atol=1e-6)
