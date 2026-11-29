# Presentation Guide: Timing, Speakers and Likely Questions

The deck (`submission/diabetes_presentation.pptx`) has 11 timed slides followed by 12 backup slides for Q&A.
Full speaker notes are embedded in each slide. All numbers come from the executed notebook.

## Timing and speakers (planned total 9:45)

| Slide | Rubric item | Time | Speaker |
|---|---|---:|---|
| 1 | Title and team | 0:15 | Speaker 1 |
| 2 | Business Understanding (20) | 0:50 | Speaker 1 |
| 3 | Data Understanding: dataset (20) | 0:45 | Speaker 2 |
| 4 | Data Understanding: exploratory findings | 0:50 | Speaker 2 |
| 5 | Data Preparation (30) | 1:00 | Speaker 3 |
| 6 | Modeling (30) | 1:00 | Speaker 3 |
| 7 | Evaluation: model comparison (30) | 1:10 | Speaker 4 |
| 8 | Evaluation: decision threshold | 1:00 | Speaker 4 |
| 9 | Evaluation: business application | 1:10 | Speaker 5 |
| 10 | Deployment (20), with short demo | 1:00 | Speaker 5 |
| 11 | Ethics, limitations, conclusion | 0:45 | Speaker 1 |

Speaking time per person: Speaker 1 about 1:50, Speaker 2 about 1:35, Speaker 3 about 2:00, Speaker 4 about 2:10,
Speaker 5 about 2:10. The notes total about 1,370 spoken words, which is 9:45 at a relaxed 140 words per minute.
Rehearse once with a timer: slide 10 is shorter if the app is shown live. Speaker order follows the order of names in
`reports/presentation_details.json`.

## Delivery tips

- Do not read the slide. Each note explains the slide in different words and adds the "why".
- Say percentages naturally ("about fifty-five percent"). Exact figures are on the slide.
- The stage strip at the top of each slide shows which CRISP-DM stage you are in; point to it at transitions.
- For a detailed question, jump to the matching backup slide (listed below) instead of answering from memory.

## Backup slides (not presented)

| Slide | Topic |
|---|---|
| 13 | Sampling validation and Phase 1 findings |
| 14 | Duplicate-pattern analysis and grouped cross-validation |
| 15 | Class imbalance experiments |
| 16 | Hyperparameter tuning results |
| 17 | Feature engineering results |
| 18 | Calibration |
| 19 | Full test metrics with confidence intervals; confusion matrices |
| 20 | ROC and precision-recall curves |
| 21 | SHAP feature importance |
| 22 | Performance across demographic groups |
| 23 | Screening simulation at 10%, 20%, 30% and 50% capacity |

## Likely questions, with concise answers

**1. Why only 20,000 records when 253,680 are available?** (backup 13)
The professor recommended a sample. We drew it once, stratified on the target, with seed 42. It keeps the same 13.9%
diabetes rate, and the largest gap from the full file across 43 proportions we compared is 0.55 percentage points.

**2. Your final accuracy is 72%, below the 86% from predicting "no diabetes" for everyone. Is the model worse?**
No. The 86% baseline finds zero cases. Ours finds 80% of them. With only 14% positives, accuracy rewards ignoring the
people we want to find, so we judged models on recall, precision, ROC-AUC and average precision.

**3. Why XGBoost when logistic regression scored slightly higher on the test set?** (backup 19)
We chose the model before opening the test set, using cross-validation, where XGBoost was best (0.417 vs 0.404).
On the test set the two are too close to separate (0.418 vs 0.432, inside the confidence interval). Switching afterwards
would be picking a model with the test set. We do not claim XGBoost is significantly better.

**4. Why didn't you balance the classes with SMOTE or class weights?** (backup 15)
We tested class weighting, undersampling and oversampling on the training data. None improved the model selection score
(0.411 to 0.414 versus 0.417), and they made the predicted probabilities less accurate. Lowering the threshold gave the
same recall without that cost. We avoided plain SMOTE because most features are yes/no or ordered codes.

**5. How was the 0.144 threshold chosen? Did you use the test set?**
No. We set a goal of finding 80% of cases and picked the threshold that achieved it on the training data, using
predictions for records the model had not seen during fitting. On the test set it delivered 80.3%.

**6. How did you prevent data leakage?**
The test set was separated first and used once at the end. Scaling, resampling, tuning and the threshold were all fitted
on training data only, inside a pipeline. The original three-class target column was removed.

**7. What is overfitting, and where did you see it?** (slide 6, backup 16)
Overfitting is when a model memorizes the training data and does worse on new data. The untuned decision tree scored 1.00
on training data but 0.18 on validation data. After limiting its depth and leaf size, both scores are about 0.36.

**8. Can the model find people with undiagnosed diabetes?**
We cannot claim that. The label is an existing, self-reported diagnosis. Testing that would need data with lab results
for people who have not been diagnosed.

**9. Does high blood pressure cause diabetes according to your model?**
No. The survey is a single snapshot, so we only see associations. Some indicators, such as cholesterol checks, are
probably results of a diagnosis rather than causes.

**10. Is the model fair?** (backup 22)
Not equally across groups. It finds 88% of reported cases among people 65 and older but 45% among adults under 50. We
recommend monitoring by group, safeguards for younger adults, and using the score only to offer screening.

**11. What does "2.77 times random" mean?** (slide 9, backup 23)
With capacity to contact 800 of 4,000 people, the model's list contains 309 reported cases. Contacting 800 people at
random would be expected to reach about 111.

**12. Why keep rows with identical answers?** (backup 14)
Different people can give the same 21 answers. About 4% of rows do, mostly healthy profiles. A check that kept identical
rows together changed the score by less than 0.003.

**13. Did feature engineering and tuning help?** (backups 16, 17)
Tuning mattered most for the decision tree and random forest, where it removed overfitting. Four engineered features
added about 0.01 to the score for logistic regression and XGBoost and nothing for random forest.

**14. Is the app's score a probability of having diabetes?** (backup 18)
It is the estimated likelihood that someone with those survey answers reported a diagnosis in the 2015 data. It matches
observed rates well in our test, but it is not a clinically validated medical risk.

**15. What would you improve with more time?**
Add lab values and family history, use the full dataset for tighter estimates, test age-specific thresholds, and validate
on current local data that includes people without a prior diagnosis.
