# Diabetes Screening Prioritization Using Machine Learning

CIS 412 · Team Project Phase 2 · Team Dhurandhars

Pranshu Ghori · Divya Siri Yadav Sulam · Janvee Himanshu Katargamwala · Satyam Chandrakant Patel · Dharmil Desai

Health departments cannot screen everyone for diabetes. This project uses 21 survey indicators from the CDC BRFSS
2015 survey to rank people by how likely they are to have diabetes, so that limited screening resources reach more
cases. The project follows the CRISP-DM framework.

- **Live app:** https://diabetes-screening-prioritization.streamlit.app
- **Repository:** https://github.com/PranshuGhori/diabetes-screening-support

> Educational prototype for screening support. It is not a medical diagnosis tool.

## Files

| File | Purpose |
|---|---|
| `diabetes_analysis.ipynb` | The full analysis, with outputs |
| `diabetes_sample_20000.csv` | The dataset: 20,000 respondents, 21 predictors and the target `Diabetes_binary` |
| `diabetes_presentation.pptx` | Presentation slides |
| `app.py` | Streamlit application |
| `models/` | Model and results saved by the notebook and loaded by the app |
| `requirements.txt` | Python packages |

## Results (4,000 test respondents)

| Item | Result |
|---|---|
| Selected model | XGBoost |
| ROC-AUC | 0.830 |
| Decision threshold | 0.138, chosen on training data to find 80% of cases |
| Recall / precision at the threshold | 81.1% / 30.8% |
| Contacting the top 20% of people | reaches 56.7% of diabetes cases (BMI rule 39.5%, age rule 32.0%, random 20%) |

## How to run

Python 3.12 is recommended.

```bash
pip install -r requirements.txt jupyter
```

**Notebook.** Open `diabetes_analysis.ipynb` with `diabetes_sample_20000.csv` in the same folder and choose
**Run All** (about one minute). On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

**App.**

```bash
streamlit run app.py
```

## Data

Source: [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
(Kaggle, Alex Teboul), built from the CDC Behavioral Risk Factor Surveillance System 2015. The original file has
253,680 respondents. `diabetes_sample_20000.csv` is a stratified random sample of 20,000 of them
(`random_state=42`), which keeps the original 13.9% share of diabetes cases. `Diabetes_binary` is 1 when the
respondent reports diabetes and 0 otherwise.
