"""Create the 20,000-record stratified sample used for every experiment.

Run from the project root (requires the full Kaggle source file):

    python src/create_sample.py

Outputs
-------
data/processed/diabetes_sample_20000.csv      the submission dataset
data/processed/diabetes_sample_20000.sha256   checksum of that file
reports/tables/sample_vs_full_comparison.csv  full-vs-sample audit table
reports/tables/phase1_verification.csv        Phase 1 statistics, full vs sample
reports/tables/data_quality_audit.csv         data-quality checks on the full file
reports/dataset_audit.md                      human-readable audit report

The sample is drawn once with a fixed seed. It is never regenerated to
improve model results.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "diabetes_012_health_indicators_BRFSS2015.csv"
SAMPLE_PATH = ROOT / "data" / "processed" / "diabetes_sample_20000.csv"
CHECKSUM_PATH = SAMPLE_PATH.with_suffix(".sha256")
TABLES = ROOT / "reports" / "tables"
AUDIT_MD = ROOT / "reports" / "dataset_audit.md"

SAMPLE_SIZE = 20_000
RANDOM_STATE = 42
SOURCE_TARGET = "Diabetes_012"
TARGET = "Diabetes_binary"

PREDICTORS = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]


def make_binary_target(diabetes_012: pd.Series) -> pd.Series:
    """Map the three-class label to binary: 2 (diabetes) -> 1, 0 or 1 -> 0."""
    values = set(pd.unique(diabetes_012))
    if not values <= {0, 1, 2}:
        raise ValueError(f"Unexpected Diabetes_012 values: {sorted(values)}")
    return (diabetes_012 == 2).astype(int).rename(TARGET)


def build_binary_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Return target + 21 predictors, with Diabetes_012 removed."""
    missing = [c for c in [SOURCE_TARGET, *PREDICTORS] if c not in raw.columns]
    if missing:
        raise ValueError(f"Source file is missing columns: {missing}")
    out = raw[PREDICTORS].copy()
    out.insert(0, TARGET, make_binary_target(raw[SOURCE_TARGET]))
    return out


def draw_stratified_sample(
    df: pd.DataFrame, n: int = SAMPLE_SIZE, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Stratified random sample of exactly n rows, without replacement."""
    sample, _ = train_test_split(
        df, train_size=n, stratify=df[TARGET], random_state=random_state, shuffle=True
    )
    return sample.reset_index(drop=True)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Audit helpers
# --------------------------------------------------------------------------
def bmi_category(bmi: pd.Series) -> pd.Series:
    bins = [0, 18.5, 25, 30, 35, 40, np.inf]
    labels = ["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25-29.9)",
              "Obese I (30-34.9)", "Obese II (35-39.9)", "Obese III (40+)"]
    return pd.cut(bmi, bins=bins, labels=labels, right=False)


def comparison_table(full: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(group, metric, f, s, kind="value"):
        rows.append({"group": group, "metric": metric, "full_dataset": f,
                     "sample_20000": s, "difference": s - f, "kind": kind})

    add("Size", "Observations", len(full), len(sample), "count")
    add("Target", "Negative class count", (full[TARGET] == 0).sum(), (sample[TARGET] == 0).sum(), "count")
    add("Target", "Positive class count", (full[TARGET] == 1).sum(), (sample[TARGET] == 1).sum(), "count")
    add("Target", "Positive class proportion", full[TARGET].mean(), sample[TARGET].mean(), "proportion")
    add("BMI", "Mean BMI", full["BMI"].mean(), sample["BMI"].mean())
    add("BMI", "Median BMI", full["BMI"].median(), sample["BMI"].median())
    add("BMI", "Std BMI", full["BMI"].std(), sample["BMI"].std())
    for level in sorted(full["Age"].unique()):
        add("Age distribution", f"Age code {int(level)} share",
            (full["Age"] == level).mean(), (sample["Age"] == level).mean(), "proportion")
    add("Sex", "Male share (Sex=1)", full["Sex"].mean(), sample["Sex"].mean(), "proportion")
    for col in ["HighBP", "HighChol", "Smoker", "Stroke", "HeartDiseaseorAttack",
                "PhysActivity", "DiffWalk", "AnyHealthcare", "NoDocbcCost"]:
        add("Health indicators", f"{col} = 1 share", full[col].mean(), sample[col].mean(), "proportion")
    for level in sorted(full["GenHlth"].unique()):
        add("Health indicators", f"GenHlth code {int(level)} share",
            (full["GenHlth"] == level).mean(), (sample["GenHlth"] == level).mean(), "proportion")
    for col in ["Income", "Education"]:
        for level in sorted(full[col].unique()):
            add("Socioeconomic", f"{col} code {int(level)} share",
                (full[col] == level).mean(), (sample[col] == level).mean(), "proportion")
    return pd.DataFrame(rows)


def phase1_table(full: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Recompute the four preliminary Phase 1 findings on both datasets."""
    def stats(df):
        bmi_cat = bmi_category(df["BMI"])
        return {
            "Overall positive-class prevalence": df[TARGET].mean(),
            "Prevalence, GenHlth = 1 (excellent)": df.loc[df["GenHlth"] == 1, TARGET].mean(),
            "Prevalence, GenHlth = 5 (poor)": df.loc[df["GenHlth"] == 5, TARGET].mean(),
            "Prevalence, normal BMI (18.5-24.9)": df.loc[bmi_cat == "Normal (18.5-24.9)", TARGET].mean(),
            "Prevalence, BMI 40+": df.loc[df["BMI"] >= 40, TARGET].mean(),
            "Prevalence, HighBP = 0": df.loc[df["HighBP"] == 0, TARGET].mean(),
            "Prevalence, HighBP = 1": df.loc[df["HighBP"] == 1, TARGET].mean(),
        }
    claimed = {
        "Overall positive-class prevalence": 0.139,
        "Prevalence, GenHlth = 1 (excellent)": 0.025,
        "Prevalence, GenHlth = 5 (poor)": 0.38,
        "Prevalence, normal BMI (18.5-24.9)": 0.06,
        "Prevalence, BMI 40+": 0.34,
        "Prevalence, HighBP = 0": 0.06,
        "Prevalence, HighBP = 1": 0.24,
    }
    f, s = stats(full), stats(sample)
    return pd.DataFrame({
        "statistic": list(claimed),
        "phase1_claim": list(claimed.values()),
        "full_dataset_253680": [f[k] for k in claimed],
        "sample_20000": [s[k] for k in claimed],
    })


def quality_table(raw: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    feature_dupes = full.duplicated(subset=PREDICTORS, keep=False)
    patterns = full.groupby(PREDICTORS)[TARGET].agg(["nunique", "size"])
    conflicting = patterns[patterns["nunique"] > 1]
    non_integer = int((raw.select_dtypes("number") % 1 != 0).sum().sum())
    checks = [
        ("Rows", len(raw)),
        ("Columns (source file)", raw.shape[1]),
        ("Missing values", int(raw.isna().sum().sum())),
        ("Non-integer values", non_integer),
        ("Diabetes_012 = 0 rows", int((raw[SOURCE_TARGET] == 0).sum())),
        ("Diabetes_012 = 1 rows (prediabetes, mapped to negative)", int((raw[SOURCE_TARGET] == 1).sum())),
        ("Diabetes_012 = 2 rows (mapped to positive)", int((raw[SOURCE_TARGET] == 2).sum())),
        ("BMI minimum", float(raw["BMI"].min())),
        ("BMI maximum", float(raw["BMI"].max())),
        ("Rows with BMI > 70", int((raw["BMI"] > 70).sum())),
        ("Fully duplicated rows (features + binary target)", int(full.duplicated(keep="first").sum())),
        ("Rows sharing a feature pattern with another row", int(feature_dupes.sum())),
        ("Distinct feature patterns", int(len(patterns))),
        ("Feature patterns with conflicting binary labels", int(len(conflicting))),
        ("Rows inside conflicting-label patterns", int(conflicting["size"].sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def write_audit_markdown(comp, phase1, quality, checksum) -> None:
    def fmt(v, kind):
        if kind == "count":
            return f"{int(v):,}"
        if kind == "proportion":
            return f"{v:.4f}"
        return f"{v:.3f}"

    max_abs = comp.loc[comp["kind"] == "proportion", "difference"].abs().max()
    lines = [
        "# Dataset Sampling and Validation Report",
        "",
        "Generated by `src/create_sample.py`. Do not edit by hand.",
        "",
        "## Source",
        "",
        "- File: `diabetes_012_health_indicators_BRFSS2015.csv` (Kaggle, Alex Teboul; derived from CDC BRFSS 2015)",
        "- URL: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset",
        "- The other two Kaggle files were not used: the 50/50 file is artificially balanced, and the",
        "  binary file is derived from the same survey responses, so combining files would duplicate respondents.",
        "",
        "## Target construction",
        "",
        "- `Diabetes_binary = 1` when `Diabetes_012 == 2` (diabetes)",
        "- `Diabetes_binary = 0` when `Diabetes_012` is 0 (no diabetes / only during pregnancy) or 1 (prediabetes)",
        "- `Diabetes_012` is dropped after the binary target is built, so it cannot leak into the predictors.",
        "",
        "## Sampling method",
        "",
        f"- Exactly {SAMPLE_SIZE:,} rows, stratified on `Diabetes_binary`, without replacement",
        f"- `sklearn.model_selection.train_test_split(train_size={SAMPLE_SIZE}, stratify=target, random_state={RANDOM_STATE})`",
        "- Drawn once. No rebalancing, no synthetic rows, no transformed features.",
        f"- SHA-256 of `diabetes_sample_20000.csv`: `{checksum}`",
        "",
        "## Data quality checks on the full source file",
        "",
        "| Check | Value |",
        "|---|---:|",
    ]
    for _, r in quality.iterrows():
        v = r["value"]
        lines.append(f"| {r['check']} | {int(v):,} |" if float(v).is_integer() else f"| {r['check']} | {v:.2f} |")
    lines += [
        "",
        "## Phase 1 statistics: claim vs recomputed",
        "",
        "| Statistic | Phase 1 claim | Full dataset (253,680) | Sample (20,000) |",
        "|---|---:|---:|---:|",
    ]
    for _, r in phase1.iterrows():
        lines.append(f"| {r['statistic']} | {r['phase1_claim']:.1%} | "
                     f"{r['full_dataset_253680']:.2%} | {r['sample_20000']:.2%} |")
    lines += [
        "",
        "## Full dataset vs 20,000-record sample",
        "",
        f"Largest absolute difference in any compared proportion: **{max_abs:.4f}** "
        f"({max_abs * 100:.2f} percentage points).",
        "",
        "| Group | Metric | Full dataset | Sample | Difference |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in comp.iterrows():
        diff = f"{r['difference']:+.4f}" if r["kind"] != "count" else f"{int(r['difference']):+,}"
        lines.append(f"| {r['group']} | {r['metric']} | {fmt(r['full_dataset'], r['kind'])} | "
                     f"{fmt(r['sample_20000'], r['kind'])} | {diff} |")
    lines += [
        "",
        "## Interpretation",
        "",
        "Stratification fixes the target proportion by construction. The other variables were not",
        "stratified, so their agreement with the full file reflects ordinary random sampling. The sample",
        "reproduces the source file's marginal distributions closely, but it inherits every bias of that",
        "file (self-report, nonresponse, no survey weights, 2015 data) and adds sampling variability,",
        "which matters most for small subgroups.",
        "",
    ]
    AUDIT_MD.write_text("\n".join(lines))


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    full = build_binary_frame(raw)
    sample = draw_stratified_sample(full)

    assert len(sample) == SAMPLE_SIZE
    assert list(sample.columns) == [TARGET, *PREDICTORS]
    assert SOURCE_TARGET not in sample.columns

    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_PATH, index=False)
    checksum = sha256_of(SAMPLE_PATH)
    CHECKSUM_PATH.write_text(f"{checksum}  {SAMPLE_PATH.name}\n")

    comp = comparison_table(full, sample)
    phase1 = phase1_table(full, sample)
    quality = quality_table(raw, full)
    comp.to_csv(TABLES / "sample_vs_full_comparison.csv", index=False)
    phase1.to_csv(TABLES / "phase1_verification.csv", index=False)
    quality.to_csv(TABLES / "data_quality_audit.csv", index=False)
    write_audit_markdown(comp, phase1, quality, checksum)

    print(f"Saved {SAMPLE_PATH.relative_to(ROOT)}: {sample.shape}, "
          f"positive rate {sample[TARGET].mean():.4f} (full {full[TARGET].mean():.4f})")
    print(f"SHA-256 {checksum}")
    print(phase1.to_string(index=False))
    print(quality.to_string(index=False))


if __name__ == "__main__":
    main()
