# Presentation Guide: Timing, Speakers and Likely Questions

Speaker notes are embedded in every slide of `submission/diabetes_presentation.pptx`. The notes below add
timing and Q&A preparation. All numbers come from the executed notebook.

## Suggested timing (10 minutes) and speaker split

| Slide | Topic | Time | Speaker |
|---|---|---|---|
| 1 | Title | 0:30 | Speaker 1 |
| 2 | Business problem | 1:00 | Speaker 1 |
| 3 | Dataset, target, sampling | 1:00 | Speaker 2 |
| 4 | Exploratory analysis | 1:00 | Speaker 2 |
| 5 | Preparation, imbalance, limitations | 1:00 | Speaker 3 |
| 6 | Models and tuning | 1:00 | Speaker 3 |
| 7 | Performance and selection | 1:00 | Speaker 4 |
| 8 | Threshold and explainability | 1:00 | Speaker 4 |
| 9 | Screening simulation | 1:00 | Speaker 5 |
| 10 | Streamlit app (live demo if possible) | 0:45 | Speaker 5 |
| 11 | Ethics, limitations, conclusion | 0:45 | Speaker 1 |

Adjust the split to the actual team size; every member should present at least one slide and answer at least one question.

## Likely questions and answers

**1. Why did you use only 20,000 records when 253,680 are available?**
The professor recommended a sample to keep computation manageable. We drew it once, stratified on the target with seed 42.
Across 43 proportions we compared, the largest gap from the full file is 0.55 percentage points, so the sample is a fair
miniature of the source. The cost is wider confidence intervals, which we report.

**2. Accuracy at your chosen threshold is 72%, lower than the 86% from predicting "no diabetes" for everyone. Is the model worse than nothing?**
No. The 86% model finds zero cases. Ours finds 80% of them. Accuracy rewards ignoring the minority class, which is why we
selected on average precision and recall. Lowering the threshold deliberately trades accuracy for recall.

**3. Why XGBoost if logistic regression scored higher on the test set (0.432 vs 0.418 average precision)?**
We fixed the selection rule before opening the test set: highest cross-validated average precision, where XGBoost led
(0.417 vs 0.404). The test-set difference is inside the confidence interval (0.377 to 0.464), so the test set cannot
separate them. Switching afterwards would be selecting on the test set. Our stated conclusion is that the two are equivalent
here, and a team that values transparency could reasonably deploy logistic regression.

**4. Why didn't you use SMOTE or class weights? Isn't that standard for imbalanced data?**
We tested class weighting, random under-sampling and random over-sampling inside the cross-validation folds. None improved
average precision, and all roughly doubled the Brier score (0.098 to about 0.17), meaning the probabilities stopped being
trustworthy. They only moved the operating point, which a threshold does without that damage. We avoided plain SMOTE because
18 of 21 features are binary or ordinal codes, and interpolating them creates impossible values.

**5. How did you choose the 0.144 threshold? Did you use the test set?**
No. We set a target of 80% recall and took the highest threshold that reached it on out-of-fold predictions from the
training data. On the test set it delivered 80.3% recall, so it transferred. The 80% target is our design choice; the app
and the gains chart show what other capacities deliver.

**6. How did you prevent data leakage?**
The test set was split off before any feature-target analysis and used once. Scaling, resampling, tuning, calibration
and the threshold are all fitted inside pipelines on training folds only. `Diabetes_012` was dropped after the binary
target was built. Automated tests check the split, the scaler statistics, and that resampling never touches prediction data.

**7. Can this model find people with undiagnosed diabetes?**
We cannot claim that. The label is an existing self-reported diagnosis, so the model was evaluated on people who already
know. Undiagnosed people may look different, for example less contact with healthcare. Showing that would need data with
laboratory results for people with no prior diagnosis.

**8. Does high blood pressure cause diabetes according to your model?**
No. The data is cross-sectional, so we only see associations. Some features are probably consequences of diagnosis:
having a cholesterol check is a strong predictor because diagnosed patients are monitored more, and heavy drinkers score
lower, likely because people cut down after a diagnosis.

**9. Is the model fair?**
Not uniformly. At one threshold, recall is 88% for ages 65+ but 45% for ages 18-49, and false-positive rates are higher
for older, lower-income and less-educated groups (about 50% vs 20%). For an outreach invitation, over-flagging
high-burden groups may be acceptable; under-identifying younger adults is the real concern. We recommend age-specific
safeguards and never using the score to restrict access. Race and ethnicity are not in the file, so we could not audit them.

**10. What do the duplicate rows mean, and why did you keep them?**
About 3.8% of rows share all 21 answers with another row. With coarse survey answers, different people can match, and
those rows are mostly healthy profiles (2.4% prevalence). Removing them would distort the population. A grouped
cross-validation check showed they change average precision by less than 0.003.

**11. Did feature engineering help?**
Slightly. Four engineered features added about 0.01 average precision for logistic regression and XGBoost and nothing for
random forest. The information is in the original survey answers.

**12. What would you do with more time or data?**
Add laboratory values and family history; train on all 253,680 rows to tighten intervals and subgroup estimates; test
age-specific thresholds; and validate on current local data that includes people without a prior diagnosis.

**13. What does "lift of 2.77" mean in practice?**
With capacity to contact 20% of people, model-ranked outreach finds 2.77 times as many reported cases as contacting the same
number at random: 309 cases instead of about 111 among 800 contacts.

**14. Is the app's score a probability of having diabetes?**
It is the estimated likelihood that someone with those survey answers reported a diagnosis in the 2015 data. It is well
calibrated on our test set (mean prediction 0.140 vs observed 0.139) but it is not a clinically validated medical risk.
