"""Schema, data dictionary, train/test split and preprocessing pipeline pieces."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TARGET = "Diabetes_binary"
SOURCE_TARGET = "Diabetes_012"
EXPECTED_ROWS = 20_000
TEST_SIZE = 0.20

BINARY_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk", "Sex",
]
ORDINAL_FEATURES = ["GenHlth", "Age", "Education", "Income"]
NUMERIC_FEATURES = ["BMI", "MentHlth", "PhysHlth"]

# Column order of the submitted CSV (after the target column).
PREDICTORS = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
ENGINEERED_FEATURES = ["BMI_Category", "ComorbidityCount", "LifestyleRiskCount", "Age_x_BMI"]

# Inclusive valid ranges, taken from the BRFSS 2015 codebook as used by the Kaggle file.
VALID_RANGES = {
    **{c: (0, 1) for c in BINARY_FEATURES},
    "GenHlth": (1, 5), "Age": (1, 13), "Education": (1, 6), "Income": (1, 8),
    "BMI": (12, 98), "MentHlth": (0, 30), "PhysHlth": (0, 30),
}

AGE_LABELS = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
    8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+",
}
GENHLTH_LABELS = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
EDUCATION_LABELS = {
    1: "Never attended / kindergarten only", 2: "Grades 1-8", 3: "Grades 9-11",
    4: "High school graduate / GED", 5: "Some college / technical school",
    6: "College graduate",
}
INCOME_LABELS = {
    1: "< $10,000", 2: "$10,000-14,999", 3: "$15,000-19,999", 4: "$20,000-24,999",
    5: "$25,000-34,999", 6: "$35,000-49,999", 7: "$50,000-74,999", 8: "$75,000+",
}
BMI_BINS = [0, 18.5, 25, 30, 35, 40, np.inf]
BMI_LABELS = ["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25-29.9)",
              "Obese I (30-34.9)", "Obese II (35-39.9)", "Obese III (40+)"]

DATA_DICTIONARY = pd.DataFrame(
    [
        ("Diabetes_binary", "Target", "1 = respondent reports diabetes; 0 = no diabetes, prediabetes, or diabetes only during pregnancy"),
        ("HighBP", "Binary", "1 = ever told by a health professional they have high blood pressure"),
        ("HighChol", "Binary", "1 = ever told they have high blood cholesterol"),
        ("CholCheck", "Binary", "1 = cholesterol checked within the past 5 years"),
        ("BMI", "Numerical", "Body mass index (kg/m^2), integer, 12-98"),
        ("Smoker", "Binary", "1 = smoked at least 100 cigarettes in lifetime"),
        ("Stroke", "Binary", "1 = ever told they had a stroke"),
        ("HeartDiseaseorAttack", "Binary", "1 = coronary heart disease or myocardial infarction"),
        ("PhysActivity", "Binary", "1 = physical activity in past 30 days, outside of job"),
        ("Fruits", "Binary", "1 = eats fruit one or more times per day"),
        ("Veggies", "Binary", "1 = eats vegetables one or more times per day"),
        ("HvyAlcoholConsump", "Binary", "1 = heavy drinker (men >14, women >7 drinks per week)"),
        ("AnyHealthcare", "Binary", "1 = has any kind of health care coverage"),
        ("NoDocbcCost", "Binary", "1 = needed a doctor in past 12 months but could not go because of cost"),
        ("GenHlth", "Ordinal", "Self-rated general health: 1 excellent, 2 very good, 3 good, 4 fair, 5 poor"),
        ("MentHlth", "Numerical", "Days of poor mental health in past 30 days (0-30)"),
        ("PhysHlth", "Numerical", "Days of poor physical health in past 30 days (0-30)"),
        ("DiffWalk", "Binary", "1 = serious difficulty walking or climbing stairs"),
        ("Sex", "Binary", "0 = female, 1 = male"),
        ("Age", "Ordinal", "13 five-year age bands: 1 = 18-24, 2 = 25-29, ..., 13 = 80 or older"),
        ("Education", "Ordinal", "1 = never attended/kindergarten, ..., 4 = high school graduate, 5 = some college, 6 = college graduate"),
        ("Income", "Ordinal", "Household income band: 1 = under $10,000, ..., 5 = under $35,000, ..., 8 = $75,000 or more"),
    ],
    columns=["feature", "type", "description"],
)


# --------------------------------------------------------------------------
# Loading and validation
# --------------------------------------------------------------------------
def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_schema(df: pd.DataFrame, expected_rows: int | None = EXPECTED_ROWS) -> None:
    """Raise ValueError if the frame is not the expected 22-column sample."""
    expected_cols = [TARGET, *PREDICTORS]
    if list(df.columns) != expected_cols:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")
    if SOURCE_TARGET in df.columns:
        raise ValueError("Diabetes_012 must not be present")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(df)}")
    if df.isna().any().any():
        raise ValueError("Missing values found")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be binary 0/1")
    for col, (lo, hi) in VALID_RANGES.items():
        if df[col].min() < lo or df[col].max() > hi:
            raise ValueError(f"{col} outside valid range [{lo}, {hi}]")
        if not np.allclose(df[col] % 1, 0):
            raise ValueError(f"{col} contains non-integer values")


def load_sample(path: str | Path) -> pd.DataFrame:
    """Load the submitted 20,000-row CSV and validate its schema."""
    df = pd.read_csv(path)
    validate_schema(df)
    return df


def split_data(df: pd.DataFrame):
    """80/20 stratified split -> X_train, X_test, y_train, y_test (16,000 / 4,000)."""
    X, y = df[PREDICTORS], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def bmi_category(bmi: pd.Series) -> pd.Series:
    return pd.cut(bmi, bins=BMI_BINS, labels=BMI_LABELS, right=False)


# --------------------------------------------------------------------------
# Feature engineering and preprocessing (used inside the model pipeline)
# --------------------------------------------------------------------------
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Optional, stateless feature engineering.

    Nothing is learned from the data, so this step cannot leak information.
    add_engineered : add BMI_Category, ComorbidityCount, LifestyleRiskCount, Age_x_BMI
    log_bmi        : replace BMI with log(BMI) to reduce right skew
    """

    def __init__(self, add_engineered: bool = False, log_bmi: bool = False):
        self.add_engineered = add_engineered
        self.log_bmi = log_bmi

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X[PREDICTORS].astype(float).copy()
        if self.add_engineered:
            X["BMI_Category"] = pd.cut(X["BMI"], bins=BMI_BINS, labels=False, right=False).astype(float)
            X["ComorbidityCount"] = X[["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack"]].sum(axis=1)
            X["LifestyleRiskCount"] = (
                X["Smoker"] + X["HvyAlcoholConsump"] + (1 - X["PhysActivity"])
                + (1 - X["Fruits"]) + (1 - X["Veggies"])
            )
            X["Age_x_BMI"] = X["Age"] * X["BMI"]
        if self.log_bmi:
            X["BMI"] = np.log(X["BMI"])
        return X

    def get_feature_names_out(self, input_features=None):
        names = list(PREDICTORS)
        if self.add_engineered:
            names += ENGINEERED_FEATURES
        return np.asarray(names, dtype=object)


def build_preprocessor(scale: bool, add_engineered: bool = False) -> ColumnTransformer:
    """Standardise numeric and ordinal columns (for logistic regression) or pass through.

    Binary 0/1 indicators are never scaled, which keeps their coefficients
    interpretable as the log-odds change for having the condition.
    """
    to_scale = NUMERIC_FEATURES + ORDINAL_FEATURES + (ENGINEERED_FEATURES if add_engineered else [])
    if scale:
        transformers = [("scaled", StandardScaler(), to_scale),
                        ("binary", "passthrough", BINARY_FEATURES)]
    else:
        transformers = [("all", "passthrough", to_scale + BINARY_FEATURES)]
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")
