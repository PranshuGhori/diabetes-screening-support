# Diabetes Screening Prioritization Using Machine Learning

Team Project Phase 2 · CRISP-DM · CDC BRFSS 2015 Diabetes Health Indicators

Public health departments cannot screen everyone. This project tests whether 21 survey indicators can rank
people by how likely they are to report diabetes, so that a fixed screening budget reaches more cases than
an age rule, a BMI rule or random outreach.

> **Research and decision-support prototype. Not a medical diagnosis tool.** The model estimates the
> likelihood of an *existing, self-reported* diagnosis in 2015 survey data. It is not clinically validated
> and does not predict future diabetes.

## Results (held-out test set, 4,000 records)

| Item | Result |
|---|---|
| Selected model | XGBoost (21 original + 4 engineered features), trained on the original class distribution |
| ROC-AUC | 0.830 (95% CI 0.814-0.848) |
| Average precision | 0.418 (95% CI 0.377-0.464); chance level 0.139 |
| Operating threshold | 0.144, chosen on out-of-fold training predictions for 80% recall |
| Recall / precision at threshold | 80.3% / 30.5% |
| Screening 20% of people | finds 55.5% of reported cases (lift 2.77); BMI rule 39.3%, age rule 31.7%, random 20% |

Logistic regression and random forest perform within the confidence interval of XGBoost. Class weighting,
resampling and probability calibration were tested and did not help; see the notebook for these negative results.

## Repository layout

```
data/raw/                      source file from Kaggle (not tracked; see data/raw/README.md)
data/processed/                diabetes_sample_20000.csv  + SHA-256 checksum
notebooks/diabetes_analysis.ipynb   the full, executed CRISP-DM analysis (primary deliverable)
src/create_sample.py           builds the 20,000-row stratified sample and the audit tables
src/preprocessing.py           schema, data dictionary, split, feature engineering, ColumnTransformer
src/training.py                model factories, imbalance treatments, cross-validation, tuning
src/evaluation.py              metrics, thresholds, bootstrap intervals, subgroup metrics, explanations
src/screening.py               screening-capacity simulation
models/                        best_model.joblib, all_models.joblib, model_metadata.json
reports/                       figures/, tables/, model_metrics.csv, dataset_audit.md, model_card.md,
                               rubric_compliance.md, presentation_qa.md, archive/ (first deck version)
tests/                         pytest suite (data, leakage, model, screening arithmetic, app)
app.py                         Streamlit application (4 pages)
submission/                    self-contained package for the instructor
```

## Setup

Python 3.12 is recommended.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt        # or requirements.txt for the app only
```

macOS only: XGBoost needs the OpenMP runtime (`brew install libomp`).

## How to run

```bash
# 1. Tests
pytest

# 2. Re-execute the analysis notebook (about 2 minutes); it reads data/processed/diabetes_sample_20000.csv
jupyter nbconvert --to notebook --execute --inplace notebooks/diabetes_analysis.ipynb

# 3. Streamlit app (loads the saved model; does not retrain)
streamlit run app.py

# Optional: regenerate the sample from the full Kaggle file (see data/raw/README.md)
python src/create_sample.py
```

The notebook writes the model to `models/` and all figures and tables to `reports/`. The app and the slides
read those files, so all three deliverables report the same numbers.

## Data

- Source: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
  (`diabetes_012_health_indicators_BRFSS2015.csv`, 253,680 rows).
- Target: `Diabetes_binary = 1` when `Diabetes_012 == 2`; 0 otherwise (prediabetes is in the negative class).
- Sample: exactly 20,000 rows, stratified on the target, without replacement, `random_state=42`.
- SHA-256 of `diabetes_sample_20000.csv`:
  `6428419d8985c004b570d2e521d7a011eaf0c795c74f1cd4663fcfbda0424921`
- Sampling audit: `reports/dataset_audit.md`.

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. At https://share.streamlit.io choose **Create app**, select the repository, branch `main`, main file `app.py`.
3. Under **Advanced settings** choose Python 3.12, then deploy. `requirements.txt` is installed automatically.

## Live application

- Public Streamlit URL: https://diabetes-screening-prioritization.streamlit.app (deployed from `main`, Python 3.12; verified from a signed-out browser)
- GitHub repository: https://github.com/PranshuGhori/diabetes-screening-support

## Documentation

- `reports/model_card.md`: intended use, performance, fairness and limitations.
- `reports/dataset_audit.md`: sampling method and full-versus-sample comparison.
- `reports/rubric_compliance.md`: where each grading requirement is addressed.
