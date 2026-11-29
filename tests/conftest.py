"""Shared fixtures. Run from the project root with:  pytest"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import load_sample, split_data  # noqa: E402

SAMPLE_PATH = ROOT / "data" / "processed" / "diabetes_sample_20000.csv"
RAW_PATH = ROOT / "data" / "raw" / "diabetes_012_health_indicators_BRFSS2015.csv"


@pytest.fixture(scope="session")
def sample() -> pd.DataFrame:
    return load_sample(SAMPLE_PATH)


@pytest.fixture(scope="session")
def split(sample):
    return split_data(sample)


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    if not RAW_PATH.exists():
        pytest.skip("Full source file not present (only needed to regenerate the sample)")
    return pd.read_csv(RAW_PATH)
