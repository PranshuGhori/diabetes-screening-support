"""Diabetes Screening Prioritization: Streamlit demonstration app.

Loads the model and result tables produced by notebooks/diabetes_analysis.ipynb.
Nothing is retrained here.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from src.evaluation import classification_metrics, local_contributions
from src.preprocessing import (AGE_LABELS, EDUCATION_LABELS, GENHLTH_LABELS, INCOME_LABELS,
                               PREDICTORS, TARGET, VALID_RANGES)
from src.screening import allocation_row, gains_curve, random_row

ROOT = Path(__file__).parent
MODELS, REPORTS, TABLES = ROOT / "models", ROOT / "reports", ROOT / "reports" / "tables"

BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9aa0a6"
STRATEGY_COLORS = {"Model": BLUE, "Age-based": ORANGE, "BMI-based": AQUA, "Random selection": GREY}
MODEL_COLORS = {"Logistic Regression": BLUE, "Decision Tree": ORANGE, "Random Forest": AQUA, "XGBoost": YELLOW}
DISCLAIMER = (
    "**Educational prototype, not a medical diagnosis tool.** The score estimates how likely a person with "
    "these survey answers was to *report an existing diabetes diagnosis* in the CDC BRFSS 2015 survey. "
    "It is not clinically validated, does not predict future diabetes, and must not be used to make "
    "medical, insurance or eligibility decisions. Anyone concerned about diabetes should talk to a healthcare provider."
)

st.set_page_config(page_title="Diabetes Screening Prioritization", page_icon="🩺", layout="wide")


# --------------------------------------------------------------------------
# Cached loaders (the model is loaded once, never retrained)
# --------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODELS / "best_model.joblib")


@st.cache_data
def load_metadata() -> dict:
    return json.loads((MODELS / "model_metadata.json").read_text())


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    path = REPORTS / name if (REPORTS / name).exists() else TABLES / name
    return pd.read_csv(path)


def score_people(features: pd.DataFrame) -> np.ndarray:
    return load_model().predict_proba(features[PREDICTORS].astype(float))[:, 1]


def plot_layout(fig: go.Figure, height: int = 380, **kwargs) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
                      legend=dict(orientation="h", yanchor="top", y=-0.22, x=0), **kwargs)
    return fig


def yes_no(label: str, key: str, default: bool = False, help: str | None = None) -> float:
    choice = st.radio(label, ["No", "Yes"], index=int(default), horizontal=True, key=key, help=help)
    return float(choice == "Yes")


# --------------------------------------------------------------------------
# Page 1: individual screening assessment
# --------------------------------------------------------------------------
def page_individual() -> None:
    meta = load_metadata()
    threshold = meta["threshold"]
    st.title("Individual screening assessment")
    st.warning(DISCLAIMER, icon="⚠️")
    st.write("Enter survey-style answers. The saved model returns a prioritization score. No information is stored.")

    with st.form("assessment"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Demographics")
            age = st.selectbox("Age group", list(AGE_LABELS), index=8, format_func=AGE_LABELS.get)
            sex = st.radio("Sex", [0, 1], format_func={0: "Female", 1: "Male"}.get, horizontal=True)
            education = st.selectbox("Education", list(EDUCATION_LABELS), index=3, format_func=EDUCATION_LABELS.get)
            income = st.selectbox("Household income", list(INCOME_LABELS), index=5, format_func=INCOME_LABELS.get)
            st.subheader("Healthcare access")
            any_healthcare = yes_no("Has any health care coverage", "hc", default=True)
            no_doc_cost = yes_no("Skipped a doctor visit in the past 12 months because of cost", "cost")
        with c2:
            st.subheader("Health indicators")
            bmi = st.number_input("Body mass index (BMI)", min_value=12.0, max_value=98.0, value=27.0, step=1.0,
                                  help="Weight in kg divided by height in metres squared. Valid range 12 to 98.")
            gen_hlth = st.select_slider("General health (self-rated)", options=list(GENHLTH_LABELS), value=3,
                                        format_func=GENHLTH_LABELS.get)
            high_bp = yes_no("Told by a health professional: high blood pressure", "bp")
            high_chol = yes_no("Told by a health professional: high cholesterol", "chol")
            chol_check = yes_no("Cholesterol checked in the past 5 years", "cc", default=True)
            heart = yes_no("Coronary heart disease or heart attack", "heart")
            stroke = yes_no("Ever had a stroke", "stroke")
            diff_walk = yes_no("Serious difficulty walking or climbing stairs", "walk")
        with c3:
            st.subheader("Lifestyle and wellbeing")
            phys_activity = yes_no("Physical activity in the past 30 days (outside work)", "pa", default=True)
            smoker = yes_no("Smoked at least 100 cigarettes in lifetime", "smoke")
            alcohol = yes_no("Heavy alcohol use", "alc", help="More than 14 drinks per week for men, 7 for women.")
            fruits = yes_no("Eats fruit at least once a day", "fruit", default=True)
            veggies = yes_no("Eats vegetables at least once a day", "veg", default=True)
            ment = st.slider("Days of poor mental health in the past 30", 0, 30, 0)
            phys = st.slider("Days of poor physical health in the past 30", 0, 30, 0)
        submitted = st.form_submit_button("Calculate prioritization score", type="primary")

    if not submitted:
        return

    person = pd.DataFrame([{
        "HighBP": high_bp, "HighChol": high_chol, "CholCheck": chol_check, "BMI": float(round(bmi)),
        "Smoker": smoker, "Stroke": stroke, "HeartDiseaseorAttack": heart, "PhysActivity": phys_activity,
        "Fruits": fruits, "Veggies": veggies, "HvyAlcoholConsump": alcohol, "AnyHealthcare": any_healthcare,
        "NoDocbcCost": no_doc_cost, "GenHlth": float(gen_hlth), "MentHlth": float(ment), "PhysHlth": float(phys),
        "DiffWalk": diff_walk, "Sex": float(sex), "Age": float(age), "Education": float(education),
        "Income": float(income),
    }])[PREDICTORS]

    problems = [f"{col} must be between {lo} and {hi}" for col, (lo, hi) in VALID_RANGES.items()
                if not lo <= person[col].iloc[0] <= hi]
    if problems:
        st.error("Invalid input: " + "; ".join(problems))
        return

    score = float(score_people(person)[0])
    demo = load_table("test_predictions.csv")
    percentile = float((demo["score"] < score).mean())
    top10_cut = float(demo["score"].quantile(0.90))

    if score >= top10_cut:
        band, note, box = "Highest screening priority", "Score is in the top 10% of the demonstration population.", st.error
    elif score >= threshold:
        band, note, box = "Elevated screening priority", f"Score is at or above the operating threshold of {threshold:.2f}.", st.warning
    else:
        band, note, box = "Routine priority", f"Score is below the operating threshold of {threshold:.2f}.", st.success

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Prioritization score", f"{score:.1%}", help="Estimated likelihood of reporting a diabetes diagnosis, given these answers.")
    m2.metric("Operating threshold", f"{threshold:.1%}", help="Chosen on training data to find about 80% of reported cases.")
    m3.metric("Higher than", f"{percentile:.0%} of records", help="Share of the 4,000 demonstration records with a lower score.")
    box(f"**{band}.** {note}")
    st.caption("A routine-priority result does not rule out diabetes, and an elevated result is not a diagnosis. "
               "About 7 in 10 people flagged at this threshold in the test data did not report diabetes.")

    # Feature explanation. The app model may be wrapped by a calibrator; explain the underlying pipeline.
    model = load_model()
    pipeline = model if hasattr(model, "named_steps") else model.calibrated_classifiers_[0].estimator
    contrib = local_contributions(pipeline, person).iloc[0]
    values = pipeline.named_steps["features"].transform(person).iloc[0]
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(10).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top.values, y=[f"{name} = {values[name]:g}" for name in top.index], orientation="h",
        marker_color=[BLUE if v > 0 else ORANGE for v in top.values],
        hovertemplate="%{y}<br>contribution %{x:+.3f}<extra></extra>"))
    plot_layout(fig, height=400, title="What moved this score (ten largest contributions)",
                xaxis_title="Contribution to the model's log-odds (blue raises the score, orange lowers it)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Contributions show how the model used each answer. They are not causes of diabetes. "
               "Engineered features: ComorbidityCount = high BP + high cholesterol + stroke + heart disease; "
               "Age_x_BMI = age group code × BMI; LifestyleRiskCount = smoking + heavy alcohol + inactivity + no fruit + no vegetables.")


# --------------------------------------------------------------------------
# Page 2: population screening dashboard
# --------------------------------------------------------------------------
def page_population() -> None:
    st.title("Population screening dashboard")
    st.info("Retrospective simulation on 4,000 anonymous held-out survey records (the model never saw them in training). "
            "'Cases' are respondents who already reported a diabetes diagnosis; the simulation does not show that the "
            "model finds undiagnosed diabetes.", icon="ℹ️")
    demo = load_table("test_predictions.csv")
    y = demo[TARGET].to_numpy()
    strategies = {"Model": demo["score"].to_numpy(), "Age-based": demo["Age"].to_numpy(), "BMI-based": demo["BMI"].to_numpy()}

    capacity = st.slider("Screening capacity: share of the population that can be prioritised", 5, 60, 20, step=5, format="%d%%") / 100
    rows = [allocation_row(y, s, capacity, name) for name, s in strategies.items()] + [random_row(y, capacity)]
    table = pd.DataFrame(rows)
    model_row = table.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Respondents prioritised", f"{int(model_row.prioritized):,}")
    c1.caption(f"of {len(y):,} demonstration records")
    c2.metric("Reported cases captured", f"{model_row.cases_captured:.0f}")
    c2.caption(f"{model_row.share_of_cases_captured:.1%} of all {int(y.sum())} reported cases")
    c3.metric("Precision among prioritised", f"{model_row.precision:.1%}")
    c3.caption(f"population base rate {y.mean():.1%}")
    c4.metric("Lift over random selection", f"{model_row.lift_vs_random:.2f}×")
    c4.caption("cases found per contact, relative to random outreach")

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for name, s in strategies.items():
            curve = gains_curve(y, s)
            fig.add_trace(go.Scatter(x=curve.capacity, y=curve.share_of_cases_captured, name=name, mode="lines",
                                     line=dict(color=STRATEGY_COLORS[name], width=2.5),
                                     hovertemplate="capacity %{x:.0%}<br>cases captured %{y:.1%}<extra>" + name + "</extra>"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random selection", mode="lines",
                                 line=dict(color=GREY, dash="dash", width=2), hoverinfo="skip"))
        fig.add_vline(x=capacity, line_width=1, line_color="#191919", annotation_text=f"capacity {capacity:.0%}")
        plot_layout(fig, title="Cumulative gains", xaxis=dict(title="Share of population prioritised", tickformat=".0%"),
                    yaxis=dict(title="Share of reported cases captured", tickformat=".0%"))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure(go.Bar(x=table.strategy, y=table.share_of_cases_captured,
                               marker_color=[STRATEGY_COLORS[s] for s in table.strategy],
                               text=[f"{v:.0%}" for v in table.share_of_cases_captured], textposition="outside",
                               hovertemplate="%{x}<br>%{y:.1%} of cases captured<extra></extra>"))
        plot_layout(fig, title=f"Share of reported cases captured at {capacity:.0%} capacity",
                    yaxis=dict(tickformat=".0%", range=[0, 1.08]), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Strategy comparison")
    st.dataframe(
        table.rename(columns={"strategy": "Strategy", "prioritized": "Prioritised", "cases_captured": "Cases captured",
                              "share_of_cases_captured": "Share of all cases", "precision": "Precision",
                              "negatives_prioritized": "Without diabetes, prioritised", "lift_vs_random": "Lift vs random"})
        .drop(columns="capacity")
        .style.format({"Cases captured": "{:.1f}", "Share of all cases": "{:.1%}", "Precision": "{:.1%}",
                       "Without diabetes, prioritised": "{:.1f}", "Lift vs random": "{:.2f}"}),
        hide_index=True, use_container_width=True)
    st.caption("Age-based: oldest age group first. BMI-based: highest BMI first. Ties at the cut-off are resolved in "
               "expectation, so simple rules can show fractional counts. Random selection is the analytical expectation.")


# --------------------------------------------------------------------------
# Page 3: model performance
# --------------------------------------------------------------------------
def page_performance() -> None:
    meta = load_metadata()
    metrics = load_table("model_metrics.csv")
    demo = load_table("test_predictions.csv")
    y = demo[TARGET].to_numpy()
    threshold = meta["threshold"]
    st.title("Model performance")
    st.write(f"All figures are from the untouched **{meta['test_rows']:,}-record test set**, exactly as reported in the notebook. "
             f"Selected model: **{meta['selected_model']}**, operating threshold **{threshold:.3f}**.")

    sel = meta["test_metrics_at_threshold"]
    cols = st.columns(6)
    for col, (label, key) in zip(cols, [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                                        ("F1-score", "f1"), ("ROC-AUC", "roc_auc"), ("Average precision", "average_precision")]):
        col.metric(label, f"{sel[key]:.3f}")
    st.caption("Accuracy is lower than a model that flags nobody (0.861) by design: the threshold trades accuracy for "
               "recall, because missing a case is the costlier error in screening.")

    st.subheader("Model comparison")
    show = metrics[["model", "threshold", "train_average_precision", "cv_average_precision", "test_accuracy", "test_precision",
                    "test_recall", "test_f1", "test_roc_auc", "test_average_precision", "training_time_s"]]
    show.columns = ["Model", "Threshold", "Train AP", "CV AP", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC",
                    "Average precision", "Training time (s)"]
    st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns[1:]}), hide_index=True, use_container_width=True)
    st.caption("AP = average precision (area under the precision-recall curve). Train = fitted training data; "
               "CV = 5-fold cross-validation on the 16,000 training records.")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix at the operating threshold")
        cm = meta["confusion_matrix_at_threshold"]
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig = go.Figure(go.Heatmap(z=z, x=["Predicted: no diabetes", "Predicted: diabetes"], y=["Actual: no diabetes", "Actual: diabetes"],
                                   colorscale="Blues", showscale=False, text=[[f"{v:,}" for v in r] for r in z],
                                   texttemplate="%{text}", textfont=dict(size=20), hovertemplate="%{y}<br>%{x}<br>%{z:,}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(plot_layout(fig, height=360), use_container_width=True)
        check = classification_metrics(y, demo["score"], threshold)
        st.caption(f"Recomputed live from the saved predictions: {check['tp']} true positives, {check['fn']} missed cases, "
                   f"{check['fp']} false positives.")
    with right:
        st.subheader("Global feature importance")
        imp = load_table("permutation_importance.csv").head(10).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp.importance_mean, y=imp.feature, orientation="h", marker_color=BLUE,
                               error_x=dict(type="data", array=imp.importance_std, color="#191919", thickness=1),
                               hovertemplate="%{y}<br>importance %{x:.4f}<extra></extra>"))
        plot_layout(fig, height=360, xaxis_title="Drop in average precision when the feature is shuffled")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Importance describes what the model relies on. It is not evidence of causation.")

    left, right = st.columns(2)
    score_columns = {name: "score_" + name.lower().replace(" ", "_") for name in MODEL_COLORS}
    with left:
        st.subheader("ROC curves")
        fig = go.Figure()
        for name, column in score_columns.items():
            fpr, tpr, _ = roc_curve(y, demo[column])
            auc = metrics.loc[metrics.model == name, "test_roc_auc"].iloc[0]
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} ({auc:.3f})", line=dict(color=MODEL_COLORS[name], width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color=GREY, dash="dash"), hoverinfo="skip"))
        st.plotly_chart(plot_layout(fig, xaxis_title="False positive rate", yaxis_title="True positive rate (recall)"), use_container_width=True)
    with right:
        st.subheader("Precision-recall curves")
        fig = go.Figure()
        for name, column in score_columns.items():
            precision, recall, _ = precision_recall_curve(y, demo[column])
            ap = metrics.loc[metrics.model == name, "test_average_precision"].iloc[0]
            fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=f"{name} ({ap:.3f})", line=dict(color=MODEL_COLORS[name], width=2)))
        fig.add_hline(y=float(y.mean()), line_dash="dash", line_color=GREY, annotation_text="random (prevalence)")
        st.plotly_chart(plot_layout(fig, xaxis_title="Recall", yaxis_title="Precision"), use_container_width=True)


# --------------------------------------------------------------------------
# Page 4: about and limitations
# --------------------------------------------------------------------------
def page_about() -> None:
    meta = load_metadata()
    st.title("About and limitations")
    st.warning(DISCLAIMER, icon="⚠️")
    st.markdown(f"""
### Business problem
Public health departments have limited budgets, staff and testing capacity for diabetes screening and outreach.
This project asks whether routinely collected health, lifestyle, demographic and socioeconomic indicators can
rank people by how likely they are to have diabetes, so that a fixed budget reaches more cases than a simple
age or BMI rule would.

### Data
- **Source:** [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
  (Kaggle, Alex Teboul), derived from the CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015 telephone survey.
- **Original file:** `diabetes_012_health_indicators_BRFSS2015.csv`, 253,680 responses, 21 predictors.
- **Target:** binary. 1 = respondent reports diabetes; 0 = no diabetes, prediabetes, or diabetes only during pregnancy.
- **Sample:** exactly **20,000** respondents, drawn once by stratified random sampling on the target
  (`random_state=42`), preserving the original 13.9% positive rate. The artificially balanced 50/50 Kaggle file was not used.
- **Split:** {meta['training_rows']:,} training records and {meta['test_rows']:,} test records (stratified 80/20).

### Methodology (CRISP-DM)
- Four models compared against a majority-class baseline: logistic regression, decision tree, random forest, XGBoost.
- Five-fold stratified cross-validation and randomized hyperparameter search on the training data only.
- Class weighting, under-sampling and over-sampling were tested inside the cross-validation folds. They did not
  improve ranking performance and harmed calibration, so the final model is trained on the original class distribution.
- **Selected model:** {meta['selected_model']} ({meta['feature_set'].lower()} features), chosen on cross-validated average precision.
- **Operating threshold:** {meta['threshold']:.3f}, chosen on out-of-fold training predictions to find about
  {meta['target_recall_for_threshold']:.0%} of reported cases. The test set was used once, for the final evaluation.

### Limitations
- **The label is an existing, self-reported diagnosis.** The model has not been shown to detect undiagnosed diabetes
  and does not predict who will develop diabetes.
- **Cross-sectional data.** Some inputs (general health, cholesterol checks, difficulty walking) may be consequences
  of a diagnosis. Associations are not causes.
- **2015 survey data, without survey weights.** Results describe this file, not current national prevalence.
- **Self-report and nonresponse bias.** People with poor access to healthcare are less likely to be diagnosed and
  therefore under-counted as cases.
- **Sample size.** With 20,000 records, estimates for small subgroups are uncertain.
- **No clinical validation** against laboratory measurements.

### Ethical considerations
- At one threshold for everyone, error rates differ between groups: on the test set the model found 88% of
  reported cases among people aged 65 and over but only 45% among people aged 18 to 49, and it flagged more
  people without diabetes in older, lower-income and less-educated groups.
- Income and education influence the score. The tool may be used only to *offer* screening, never to restrict
  access to care, insurance or employment.
- False positives cause unnecessary worry; false negatives can give false reassurance. A low score never rules out diabetes.
- No personal information entered in this app is stored. The dashboard uses anonymous survey records.

### Responsible use
Use the score as one input for outreach planning, with a health worker making each decision. Before any real
use the model would need validation on current, local, measured data and a fairness review with the communities affected.

---
Dataset checksum (SHA-256): `{meta['dataset_sha256']}`
Model built with scikit-learn {meta['versions']['scikit-learn']} and XGBoost {meta['versions']['xgboost']}.
""")


PAGES = {
    "Individual screening assessment": page_individual,
    "Population screening dashboard": page_population,
    "Model performance": page_performance,
    "About and limitations": page_about,
}

with st.sidebar:
    st.header("Diabetes Screening Prioritization")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("CRISP-DM team project · CDC BRFSS 2015 · educational prototype, not medical advice.")

PAGES[choice]()
