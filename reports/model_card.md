# Model Card: Diabetes Screening Prioritization Model

All figures come from the executed notebook `notebooks/diabetes_analysis.ipynb`.

## Overview

| | |
|---|---|
| Model | XGBoost classifier inside a scikit-learn / imbalanced-learn pipeline (`models/best_model.joblib`) |
| Task | Binary classification: does a survey respondent report a diabetes diagnosis? |
| Output | Score between 0 and 1: estimated likelihood of a reported diagnosis |
| Inputs | 21 BRFSS indicators (14 binary, 4 ordinal, 3 numerical) plus 4 features derived from them inside the pipeline |
| Hyperparameters | 147 trees, depth 3, learning rate 0.065, subsample 0.87, colsample 0.93, lambda 0.71, min_child_weight 1 |
| Imbalance handling | None (original class distribution); operating point set by threshold |
| Calibration | None needed (out-of-fold Brier 0.098; Platt and isotonic gave no improvement) |
| Operating threshold | 0.1436 (highest threshold with at least 80% out-of-fold recall) |
| Random seed | 42 throughout |

## Intended use

- **Intended:** teaching and research; illustrating how a health department could rank an outreach population
  when screening capacity is limited, with a health worker making each decision.
- **Not intended:** diagnosing diabetes; predicting future diabetes; decisions about insurance, employment,
  eligibility or access to care; any use without validation on current local data.

## Data

- CDC BRFSS 2015 extract from Kaggle (253,680 responses). A stratified random sample of 20,000 respondents
  (13.9% positive) was used: 16,000 for training and cross-validation, 4,000 for the final test.
- Label: self-reported diagnosed diabetes. Prediabetes and gestational-only diabetes are in the negative class.
- No survey weights. Race/ethnicity and geography are not available.

## Performance on the test set (4,000 records, 557 positive)

| Metric (threshold 0.1436) | Estimate | 95% bootstrap CI |
|---|---|---|
| Recall | 0.803 | 0.772-0.836 |
| Precision | 0.305 | 0.282-0.330 |
| Specificity | 0.705 | 0.690-0.721 |
| F1 | 0.442 | 0.416-0.469 |
| Accuracy | 0.718 | 0.705-0.733 |
| Balanced accuracy | 0.754 | 0.737-0.772 |
| ROC-AUC | 0.830 | 0.814-0.848 |
| Average precision | 0.418 | 0.377-0.464 |
| Brier score | 0.097 | 0.091-0.103 |

Confusion matrix: 447 true positives, 110 false negatives, 1,017 false positives, 2,426 true negatives.

Comparison models on the same test set (average precision / ROC-AUC): logistic regression 0.432 / 0.826,
random forest 0.412 / 0.828, decision tree 0.371 / 0.802, majority-class dummy 0.139 / 0.500.
XGBoost was selected on cross-validation before the test set was examined; its test-set difference from
logistic regression is within the confidence interval.

## Screening simulation (retrospective, test set)

| Capacity | Model | BMI rule | Age rule | Random |
|---|---|---|---|---|
| 10% | 35.2% of cases (lift 3.52) | 22.6% | 14.4% | 10% |
| 20% | 55.5% (lift 2.77) | 39.3% | 31.7% | 20% |
| 30% | 73.6% (lift 2.45) | 54.5% | 45.6% | 30% |
| 50% | 90.3% (lift 1.81) | 74.5% | 70.0% | 50% |

## Most influential features

Permutation importance (drop in test average precision): GenHlth 0.077, BMI 0.073, Age 0.031, HighBP 0.022,
HighChol 0.010. All other features are below 0.007. Importance is not causation: `CholCheck` and
`HvyAlcoholConsump` in particular reflect contact with healthcare and behaviour after diagnosis.

## Fairness (test set, threshold 0.1436; groups with at least 200 people and 30 cases)

| Group | Recall | False-positive rate |
|---|---|---|
| Age 18-49 / 50-64 / 65+ | 0.45 / 0.78 / 0.88 | 0.10 / 0.29 / 0.50 |
| Female / Male | 0.79 / 0.81 | 0.27 / 0.33 |
| Income under 25k / 25-50k / 50k+ | 0.88 / 0.78 / 0.74 | 0.48 / 0.35 / 0.20 |
| No HS diploma / HS / some college / college | 0.91 / 0.84 / 0.80 / 0.73 | 0.53 / 0.37 / 0.31 / 0.22 |
| No cost barrier / skipped doctor due to cost | 0.81 / 0.72 | 0.29 / 0.39 |

Respondents without health coverage (211 people, 25 cases) are below the support rule and are not reported.
The main concern is under-identification of adults under 50 with diabetes.

## Limitations

- The label is a known, self-reported diagnosis. Ability to find undiagnosed diabetes is untested.
- Cross-sectional data: some inputs may be consequences of diagnosis; associations are not causal.
- Data are from 2015, unweighted, and subject to self-report and nonresponse bias.
- 20,000-record sample: confidence intervals are several points wide; small subgroups cannot be assessed.
- Not clinically validated.

## Recommendations for responsible use

Keep a human decision-maker in the loop; use the score only to offer services; report subgroup error rates;
consider safeguards for under-50s; re-train and validate on current local data before any real use; monitor for drift.
