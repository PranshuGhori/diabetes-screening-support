# Submission Package: Diabetes Screening Prioritization Using Machine Learning

| File | Purpose |
|---|---|
| `diabetes_sample_20000.csv` | The exact 20,000-record dataset used for every result (21 predictors + `Diabetes_binary`) |
| `diabetes_sample_20000.sha256` | SHA-256 checksum of that file; the notebook verifies it on load |
| `diabetes_analysis.ipynb` | Fully executed CRISP-DM notebook (primary deliverable) |
| `diabetes_presentation.pptx` | 11-slide presentation with speaker notes |
| `src/` | Helper modules imported by the notebook |
| `audit_tables/` | Full-dataset vs sample comparison produced when the sample was drawn (read by the notebook) |
| `requirements.txt` | Pinned Python dependencies |

## Re-running the notebook

The notebook needs only the files in this folder. It does not download or need the full 253,680-row source file.

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.12 recommended
pip install -r requirements.txt jupyter
jupyter nbconvert --to notebook --execute --inplace diabetes_analysis.ipynb
```

or open `diabetes_analysis.ipynb` in Jupyter and choose **Run All** (about 2 minutes). On macOS, XGBoost
needs the OpenMP runtime: `brew install libomp`.

When run from this folder the notebook loads `./diabetes_sample_20000.csv` and writes its figures, tables
and model files to `./outputs/`. Results are deterministic (seed 42); training times vary by machine.

## Dataset

- Source: CDC BRFSS 2015 "Diabetes Health Indicators" (Kaggle, Alex Teboul),
  file `diabetes_012_health_indicators_BRFSS2015.csv`,
  https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- `Diabetes_binary` = 1 when the original `Diabetes_012` = 2 (diabetes), otherwise 0.
- Stratified random sample of exactly 20,000 rows, without replacement, `random_state=42`
  (`src/create_sample.py`). Not rebalanced; 13.9% positive, as in the source file.

This is a research and screening decision-support prototype, not a medical diagnosis tool.
