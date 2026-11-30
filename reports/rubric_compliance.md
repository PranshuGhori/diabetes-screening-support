# Rubric Compliance Checklist

Where each grading requirement is addressed. "NB" = `notebooks/diabetes_analysis.ipynb` (identical copy in `submission/`).

## Business Understanding (20)

| Requirement | Where |
|---|---|
| Business problem, objective, five project questions | NB 1.1-1.2; slide 2 |
| Stakeholders | NB 1.3; slide 2 |
| Success criteria, benefits, limitations, "not a diagnosis" | NB 1.4-1.5; app page 4 |
| Answers to the business questions | NB 7.1; slide 11 |

## Data Understanding (20)

| Requirement | Where |
|---|---|
| Source selection and binary target rationale | NB 2.1; `reports/dataset_audit.md`; slide 3 |
| Dimensions, types, missing, invalid, unique values, descriptive statistics | NB 2.2 |
| Data dictionary with feature types | NB 2.2; `src/preprocessing.py` (`DATA_DICTIONARY`) |
| Sample vs full dataset comparison | NB 2.3; `reports/tables/sample_vs_full_comparison.csv`; backup slide 13 |
| Phase 1 findings verified (full file vs sample, labelled) | NB 2.3; `reports/tables/phase1_verification.csv`; slide 4 |
| Target distribution and class imbalance explanation | NB 2.4 (Fig. 1) |
| EDA on training data only: BMI, age, BMI category, BP and other indicators, general health, income, education, heatmap, multivariate | NB 2.5 (Figs. 2-9) |
| Business significance of each finding | NB 2.5 interpretation table |
| Bias and limitations (sampling vs imbalance, weights, 2015, self-report, temporal) | NB 2.6 |

## Data Preparation (30)

| Requirement | Where |
|---|---|
| Schema, range, missing-value and target validation | NB 3.1; `src/preprocessing.py`; `tests/test_sample.py` |
| Duplicates, conflicting labels, inflation check, grouped-split sensitivity | NB 3.2; `reports/tables/duplicate_sensitivity.csv` |
| 16,000 / 4,000 stratified split, 5-fold stratified CV, test set untouched | NB 2.5, 3.3; `tests/test_pipeline.py` |
| Pipeline and ColumnTransformer; treatment by feature type; scaling for logistic regression | NB 3.4; `src/preprocessing.py`, `src/training.py` |
| Feature engineering evaluated by cross-validation (including a negative result) | NB 3.5; `reports/tables/feature_engineering_results.csv` |
| Class imbalance: none vs class weight vs under- and over-sampling, inside CV folds | NB 4.3, 4.5; `reports/tables/imbalance_comparison*.csv`; slide 5 |
| Leakage prevention | NB 3.3-3.4, 4.6-4.7; `tests/test_pipeline.py` |

## Modeling (30)

| Requirement | Where |
|---|---|
| Dummy baseline and four models, each explained and justified | NB 4.1-4.2 |
| Baseline versions with training vs CV performance; over/underfitting | NB 4.2, 4.4 (Fig. 11) |
| Hyperparameter tuning (RandomizedSearchCV), selected hyperparameters, training time | NB 4.4; `reports/tables/tuned_cv_results.csv`; slide 6 |
| Model selection on validation evidence before the test set | NB 4.5; `reports/tables/model_selection.csv` |
| Calibration on out-of-fold predictions | NB 4.6 (Fig. 12) |
| Saved pipeline and models | NB 6.1; `models/` |

## Evaluation (30)

| Requirement | Where |
|---|---|
| Accuracy, balanced accuracy, precision, recall, specificity, F1, ROC-AUC, average precision, Brier, confusion matrix | NB 5.1-5.2; `reports/model_metrics.csv` |
| Consolidated comparison table (train, CV, test, time) | NB 5.1; slide 7; app page 3 |
| Comparison chart, confusion matrices, ROC and PR curves, train vs validation, calibration curve | NB Figs. 11, 14-18 |
| Confidence intervals | NB 5.2; `reports/tables/test_metrics_confidence_intervals.csv` |
| Threshold optimisation on out-of-fold predictions; charts; default vs selected confusion matrices | NB 4.7 (Fig. 13), 5.2 (Fig. 17); slide 8 |
| Screening resource allocation at 10/20/30/50% vs random, age, BMI; gains, lift, capacity charts | NB 5.3 (Fig. 19); `src/screening.py`; slide 9; app page 2 |
| Explainability: coefficients, permutation importance, SHAP, individual explanations | NB 5.4 (Figs. 20-23); slide 8 |
| Fairness by age, sex, income, education, healthcare access with minimum-support rule; ethics and mitigations | NB 5.5 (Fig. 24); `reports/model_card.md`; slide 11 |
| Discussion: best model, overfitting, imbalance, tuning, trade-offs, improvements, negative results | NB 5.1-5.2 interpretations, 7.2 |

## Deployment (20, plus extra credit)

| Requirement | Where |
|---|---|
| Streamlit app loading the saved pipeline (no retraining) | `app.py` |
| Page 1 individual assessment with validated inputs, score, priority band, explanation, disclaimer | `app.py` `page_individual` |
| Page 2 population dashboard with adjustable capacity and strategy comparison | `app.py` `page_population` |
| Page 3 model performance (table, metrics, confusion matrix, ROC, PR, importance) | `app.py` `page_performance` |
| Page 4 about and limitations | `app.py` `page_about` |
| Deployment preparation | `requirements.txt`, `.streamlit/config.toml`, README "Deploying" |
| Public URL (extra credit) | https://diabetes-screening-prioritization.streamlit.app (verified from a signed-out browser; all four pages load and report the notebook's numbers) |

## Presentation Slide Formatting (10)

The deck was revised for a business-school audience: one message per slide, plain language, and a CRISP-DM stage strip
on every slide. Technical detail moved to backup slides and remains in the notebook. The first, more technical version
is kept in `reports/archive/`.

| Slide | Rubric item | What the instructor can assess |
|---|---|---|
| 1 | Title | Project, course, Team Dhurandhars, five members |
| 2 | Business Understanding (20) | Problem, limited resources, why ML, benefits, stakeholders, central business question |
| 3 | Data Understanding (20) | BRFSS 2015, 253,680 to 20,000 stratified sample, 21 predictors in four groups, binary target, 14% / 86%, data quality |
| 4 | Data Understanding | Prevalence by general health, BMI, age, blood pressure; takeaway |
| 5 | Data Preparation (30) | Six-step workflow; missing values and duplicates; feature engineering; scaling; 16,000 / 4,000 split; imbalance treatments tested |
| 6 | Modeling (30) | Baseline + four models and why; 5-fold CV; tuning; training vs validation performance and overfitting; selection |
| 7 | Evaluation (30) | Test accuracy, precision, recall, F1, ROC-AUC, average precision for all models; why accuracy misleads |
| 8 | Evaluation | Threshold 0.50 vs 0.144; recall 14.2% to 80.3%; cases found 79 to 447; precision trade-off; top five indicators |
| 9 | Evaluation / business value | 20% capacity: model 55.5%, BMI 39.3%, age 31.7%, random 20%; 2.77x random; retrospective caveat |
| 10 | Deployment (20) | Streamlit app, four pages, screenshots, repository link |
| 11 | Ethics and conclusion | Limitations, fairness finding by age, recommendations, answer to the business question |
| 12-23 | Backup (Q&A only) | Sampling validation, duplicates, imbalance, tuning, feature engineering, calibration, confidence intervals, ROC/PR, SHAP, fairness, all capacities |

| Requirement | Where |
|---|---|
| Consistent fonts, colors, layouts; speaker notes for five presenters | `submission/diabetes_presentation.pptx`, built by `src/make_presentation.py` from the saved result tables |
| Timing plan (9:45), speaker split, Q&A answers | `reports/presentation_qa.md` |
| Model improvement methods explained | Slides 5, 6 and 8 (feature engineering, cross-validation, tuning, threshold) |
| **To complete by the team:** four remaining member names on slide 1 | `reports/presentation_details.json`, then `python src/make_presentation.py` |

## Python Code Execution and Results Validation (20)

| Requirement | Where |
|---|---|
| Notebook executes top to bottom from the submitted CSV with relative paths | NB; verified in `submission/` |
| Fixed random seed (42) everywhere | `src/preprocessing.py` `RANDOM_STATE` |
| Tests: target, sampling, sample size, schema, no `Diabetes_012`, split sizes, leakage, preprocessing, inference, screening arithmetic, artifact loading, app | `tests/` (`pytest`) |
| Submitted dataset identical to the analysis dataset (SHA-256) | `data/processed/diabetes_sample_20000.sha256`; `tests/test_sample.py` |
| App, notebook and slides report the same numbers | `tests/test_model.py`, `tests/test_app.py`; slides generated from saved tables |

## Deliverables

| # | Deliverable | Location |
|---|---|---|
| 1 | Standalone sample dataset | `submission/diabetes_sample_20000.csv` |
| 2 | Executed notebook | `submission/diabetes_analysis.ipynb` |
| 3 | Presentation | `submission/diabetes_presentation.pptx` |
| 4 | Helper modules and dependencies | `submission/src/`, `submission/requirements.txt`, `submission/README.md` |
| 5 | App URL and repository link | README "Live application" |
| 6-8 | Source acquisition, sampling script, sampling report | `data/raw/README.md`, `src/create_sample.py`, `reports/dataset_audit.md` |
| 9-11 | Model artifacts, evaluation results, figures | `models/`, `reports/` |
| 12-17 | App, requirements, repository, README, model card, this checklist | project root, `reports/` |
