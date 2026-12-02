"""Diabetes Screening Prioritization: Streamlit app.

Loads the model and results saved by diabetes_analysis.ipynb. Nothing is retrained here.

Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

MODELS = Path(__file__).parent / "models"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9aa0a6"

AGE_LABELS = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
              8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80 or older"}
GENHLTH_LABELS = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
EDUCATION_LABELS = {1: "Never attended school / kindergarten only", 2: "Grades 1-8", 3: "Grades 9-11",
                    4: "High school graduate / GED", 5: "Some college / technical school", 6: "College graduate"}
INCOME_LABELS = {1: "Under $10,000", 2: "$10,000-14,999", 3: "$15,000-19,999", 4: "$20,000-24,999",
                 5: "$25,000-34,999", 6: "$35,000-49,999", 7: "$50,000-74,999", 8: "$75,000 or more"}

DISCLAIMER = ("**Educational prototype, not a medical diagnosis.** The score is based on 2015 survey data and has "
              "not been clinically validated. Anyone concerned about diabetes should talk to a healthcare provider.")

st.set_page_config(page_title="Diabetes Screening Prioritization", page_icon="🩺", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "best_model.joblib")


@st.cache_data
def load_metadata():
    return json.loads((MODELS / "model_metadata.json").read_text())


def yes_no(label, default=False, help=None):
    choice = st.radio(label, ["No", "Yes"], index=int(default), horizontal=True, help=help)
    return float(choice == "Yes")


def page_assessment():
    meta = load_metadata()
    threshold = meta["threshold"]
    st.title("Screening assessment")
    st.warning(DISCLAIMER, icon="⚠️")
    st.write("Enter a person's survey answers. The model returns a score for how likely they are to have diabetes. "
             "Nothing you enter is stored.")

    with st.form("assessment"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("About the person")
            age = st.selectbox("Age group", list(AGE_LABELS), index=8, format_func=AGE_LABELS.get)
            sex = st.radio("Sex", [0, 1], format_func={0: "Female", 1: "Male"}.get, horizontal=True)
            education = st.selectbox("Education", list(EDUCATION_LABELS), index=3, format_func=EDUCATION_LABELS.get)
            income = st.selectbox("Household income", list(INCOME_LABELS), index=5, format_func=INCOME_LABELS.get)
            any_healthcare = yes_no("Has health care coverage", default=True)
            no_doc_cost = yes_no("Skipped a doctor visit in the past year because of cost")
        with c2:
            st.subheader("Health")
            bmi = st.number_input("Body mass index (BMI)", min_value=12, max_value=98, value=27)
            gen_hlth = st.select_slider("General health (self-rated)", options=list(GENHLTH_LABELS), value=3,
                                        format_func=GENHLTH_LABELS.get)
            high_bp = yes_no("High blood pressure")
            high_chol = yes_no("High cholesterol")
            chol_check = yes_no("Cholesterol checked in the past 5 years", default=True)
            heart = yes_no("Heart disease or heart attack")
            stroke = yes_no("Ever had a stroke")
            diff_walk = yes_no("Serious difficulty walking or climbing stairs")
        with c3:
            st.subheader("Lifestyle")
            phys_activity = yes_no("Physical activity in the past 30 days", default=True)
            smoker = yes_no("Smoked at least 100 cigarettes in lifetime")
            alcohol = yes_no("Heavy alcohol use", help="More than 14 drinks per week for men, 7 for women.")
            fruits = yes_no("Eats fruit at least once a day", default=True)
            veggies = yes_no("Eats vegetables at least once a day", default=True)
            ment_hlth = st.slider("Days of poor mental health in the past 30", 0, 30, 0)
            phys_hlth = st.slider("Days of poor physical health in the past 30", 0, 30, 0)
        submitted = st.form_submit_button("Calculate score", type="primary")

    if not submitted:
        return

    answers = {
        "HighBP": high_bp, "HighChol": high_chol, "CholCheck": chol_check, "BMI": bmi, "Smoker": smoker,
        "Stroke": stroke, "HeartDiseaseorAttack": heart, "PhysActivity": phys_activity, "Fruits": fruits,
        "Veggies": veggies, "HvyAlcoholConsump": alcohol, "AnyHealthcare": any_healthcare,
        "NoDocbcCost": no_doc_cost, "GenHlth": gen_hlth, "MentHlth": ment_hlth, "PhysHlth": phys_hlth,
        "DiffWalk": diff_walk, "Sex": sex, "Age": age, "Education": education, "Income": income,
    }
    person = pd.DataFrame([answers])[meta["features"]].astype(float)
    score = float(load_model().predict_proba(person)[0, 1])

    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Model score", f"{score:.1%}")
    c2.metric("Screening threshold", f"{threshold:.1%}")
    if score >= threshold:
        st.error("**Prioritize for screening.** The score is at or above the threshold.")
    else:
        st.success("**Routine priority.** The score is below the threshold.")
    st.caption("The threshold was chosen to find about 80% of people with diabetes. About 7 in 10 people above it "
               "do not have diabetes, and a score below it does not rule diabetes out.")


def page_performance():
    meta = load_metadata()
    results = pd.read_csv(MODELS / "test_results.csv")
    predictions = pd.read_csv(MODELS / "test_predictions.csv")
    threshold = meta["threshold"]

    st.title("Model performance")
    st.write(f"Results on the **{meta['test_rows']:,} test respondents** the models did not see during training. "
             f"Selected model: **{meta['selected_model']}**.")

    st.subheader(f"{meta['selected_model']} at the screening threshold ({threshold:.3f})")
    selected = meta["test_metrics_selected_threshold"]
    labels = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score", "roc_auc": "ROC-AUC"}
    for col, (key, label) in zip(st.columns(5), labels.items()):
        col.metric(label, f"{selected[key]:.3f}")

    st.subheader("All models at the default 0.50 threshold")
    table = results.rename(columns={"model": "Model", **labels})
    st.dataframe(table.style.format({label: "{:.3f}" for label in labels.values()}), hide_index=True, width="stretch")
    st.caption("Accuracy is about 86% for every model, including the baseline that finds no cases, because only 14% of "
               "respondents have diabetes. ROC-AUC and recall are the more useful measures.")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix at the screening threshold")
        cm = meta["confusion_matrix_selected_threshold"]
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig = go.Figure(go.Heatmap(z=z, x=["Predicted: no diabetes", "Predicted: diabetes"],
                                   y=["Actual: no diabetes", "Actual: diabetes"], colorscale="Blues", showscale=False,
                                   text=[[f"{v:,}" for v in row] for row in z], texttemplate="%{text}", textfont=dict(size=20)))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("ROC curves")
        fig = go.Figure()
        for name in predictions.columns[1:]:
            fpr, tpr, _ = roc_curve(predictions["actual"], predictions[name])
            auc = results.loc[results["model"] == name, "roc_auc"].iloc[0]
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} ({auc:.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(color=GREY, dash="dash")))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="False positive rate",
                          yaxis_title="True positive rate (recall)", legend=dict(x=0.45, y=0.05))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Most important indicators")
    importance = pd.Series(meta["feature_importance"]).head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=importance.values, y=importance.index, orientation="h", marker_color=BLUE))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Relative importance in the model")
    st.plotly_chart(fig, width="stretch")
    st.caption("Importance shows what the model relies on. It does not show what causes diabetes.")


PAGES = {"Screening assessment": page_assessment, "Model performance": page_performance}

with st.sidebar:
    st.header("Diabetes Screening Prioritization")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("CIS 412 team project · Team Dhurandhars · CDC BRFSS 2015 data · not medical advice.")

PAGES[choice]()
