"""Target construction, stratified sampling and the submitted CSV."""
import filecmp

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, SAMPLE_PATH
from src.create_sample import PREDICTORS, build_binary_frame, draw_stratified_sample, make_binary_target
from src.preprocessing import TARGET, sha256_of, validate_schema


def test_binary_target_mapping():
    out = make_binary_target(pd.Series([0, 1, 2, 2, 0, 1]))
    assert out.tolist() == [0, 0, 1, 1, 0, 0]


def test_binary_target_rejects_unknown_codes():
    with pytest.raises(ValueError):
        make_binary_target(pd.Series([0, 3]))


def test_build_binary_frame_drops_source_target():
    raw = pd.DataFrame({"Diabetes_012": [0, 1, 2], **{c: [1, 1, 1] for c in PREDICTORS}})
    out = build_binary_frame(raw)
    assert "Diabetes_012" not in out.columns
    assert list(out.columns) == [TARGET, *PREDICTORS]
    assert out[TARGET].tolist() == [0, 0, 1]


def test_stratified_sample_is_exact_reproducible_and_without_replacement():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({TARGET: (rng.random(5000) < 0.14).astype(int), "row": np.arange(5000)})
    a = draw_stratified_sample(frame, n=1000, random_state=42)
    b = draw_stratified_sample(frame, n=1000, random_state=42)
    assert len(a) == 1000
    assert a.equals(b)
    assert a["row"].is_unique
    assert abs(a[TARGET].mean() - frame[TARGET].mean()) < 0.001


def test_saved_sample_schema(sample):
    assert sample.shape == (20_000, 22)
    assert list(sample.columns) == [TARGET, *PREDICTORS]
    assert "Diabetes_012" not in sample.columns
    assert not any(c.lower().startswith("unnamed") for c in sample.columns)
    validate_schema(sample)


def test_saved_sample_keeps_original_imbalance(sample):
    assert int(sample[TARGET].sum()) == 2787
    assert sample[TARGET].mean() == pytest.approx(0.1393, abs=0.0005)


def test_checksum_matches_recorded_value():
    recorded = SAMPLE_PATH.with_suffix(".sha256").read_text().split()[0]
    assert sha256_of(SAMPLE_PATH) == recorded


def test_submission_copy_is_identical():
    copy = ROOT / "submission" / "diabetes_sample_20000.csv"
    if not copy.exists():
        pytest.skip("submission folder not built yet")
    assert filecmp.cmp(SAMPLE_PATH, copy, shallow=False)


def test_sample_regenerates_identically_from_raw(raw, sample):
    regenerated = draw_stratified_sample(build_binary_frame(raw))
    pd.testing.assert_frame_equal(regenerated.astype(float), sample.astype(float))


def test_full_file_target_counts(raw):
    full = build_binary_frame(raw)
    assert len(full) == 253_680
    assert int(full[TARGET].sum()) == int((raw["Diabetes_012"] == 2).sum()) == 35_346
