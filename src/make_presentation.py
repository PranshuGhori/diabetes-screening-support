"""Build submission/diabetes_presentation.pptx from the saved result tables.

Run from the project root after the notebook has been executed:

    python src/make_presentation.py

Every number on the slides is read from reports/ or models/ (written by the
notebook), so the deck cannot drift from the executed results. Team details and
the deployed app URL are read from reports/presentation_details.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import GENHLTH_LABELS, TARGET, bmi_category, load_sample, split_data  # noqa: E402

REPORTS, TABLES, MODELS = ROOT / "reports", ROOT / "reports" / "tables", ROOT / "models"
SLIDE_FIGS = REPORTS / "figures" / "slides"
OUT = ROOT / "submission" / "diabetes_presentation.pptx"

NAVY, BLUE, ORANGE, AQUA, YELLOW = "0B2545", "257DE0", "F47230", "00B894", "F2A600"
GREY, INK, LIGHT, MID = "9AA0A6", "222222", "F3F6FA", "5A6470"
FONT = "Calibri"
MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]


def rgb(hex_code: str) -> RGBColor:
    return RGBColor.from_string(hex_code)


def h(hex_code: str) -> str:
    return "#" + hex_code


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
meta = json.loads((MODELS / "model_metadata.json").read_text())
metrics = pd.read_csv(REPORTS / "model_metrics.csv").set_index("model")
tuned = pd.read_csv(TABLES / "tuned_cv_results.csv").set_index("model")
imbalance = pd.read_csv(TABLES / "imbalance_comparison_tuned_selected.csv").set_index("treatment")
screening = pd.read_csv(TABLES / "screening_simulation.csv")
gains = pd.read_csv(TABLES / "gains_curves.csv")
importance = pd.read_csv(TABLES / "permutation_importance.csv")
fairness = pd.read_csv(TABLES / "fairness_subgroups.csv")
ci = pd.read_csv(TABLES / "test_metrics_confidence_intervals.csv").set_index("metric")
phase1 = pd.read_csv(TABLES / "phase1_verification.csv").set_index("statistic")
audit = pd.read_csv(TABLES / "sample_vs_full_comparison.csv")
thresholds = pd.read_csv(TABLES / "threshold_analysis_oof.csv")
calibration = pd.read_csv(TABLES / "calibration_comparison.csv").set_index("version")
details_path = REPORTS / "presentation_details.json"
details = json.loads(details_path.read_text()) if details_path.exists() else {}
TEAM = details.get("team_name", "[Team name]")
MEMBERS = details.get("members", ["[Member 1 full name]", "[Member 2 full name]", "[Member 3 full name]", "[Member 4 full name]"])
COURSE = details.get("course", "CIS 412 · Team Project Phase 2")
APP_URL = details.get("app_url", "")
REPO_URL = details.get("repo_url", "")

BEST = meta["selected_model"]
SEL = metrics.loc[f"{BEST} (selected)"]
THR = meta["threshold"]
cm = meta["confusion_matrix_at_threshold"]


def scr(strategy: str, capacity: float) -> pd.Series:
    return screening[(screening.strategy == strategy) & np.isclose(screening.capacity, capacity)].iloc[0]


# --------------------------------------------------------------------------
# Slide charts (large type, one message each)
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b8b8b8", "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e8e8e8",
    "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def pct(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(lambda v, _: f"{v:.0%}")


def save(fig, name: str) -> Path:
    SLIDE_FIGS.mkdir(parents=True, exist_ok=True)
    path = SLIDE_FIGS / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_eda() -> Path:
    X_train, _, y_train, _ = split_data(load_sample(ROOT / "data" / "processed" / "diabetes_sample_20000.csv"))
    train = X_train.assign(y=y_train)
    panels = [
        ("General health (self-rated)", train.groupby("GenHlth").y.mean().rename(index={k: v.replace("Very good", "Very\ngood") for k, v in GENHLTH_LABELS.items()})),
        ("BMI category", train.groupby(bmi_category(train.BMI), observed=True).y.mean()
            .rename(index=lambda s: s.split(" (")[0].replace("Underweight", "Under-\nweight").replace("Overweight", "Over-\nweight")
                    .replace("Obese ", "Obese\n"))),
        ("High BP", train.groupby("HighBP").y.mean().rename(index={0: "No", 1: "Yes"})),
        ("Age group", train.groupby(pd.cut(train.Age, [0, 4, 6, 8, 10, 13], labels=["18-39", "40-49", "50-59", "60-69", "70+"]),
                                    observed=True).y.mean()),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), gridspec_kw={"width_ratios": [5, 6, 2.6, 5]})
    for ax, (title, series) in zip(axes, panels):
        bars = ax.bar(range(len(series)), series.values, color=h(BLUE), width=0.7)
        for b, v in zip(bars, series.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.0%}", ha="center", fontsize=12)
        ax.set_xticks(range(len(series)), series.index, fontsize=11)
        ax.set_title(title); ax.set_ylim(0, 0.44); pct(ax); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share reporting diabetes")
    fig.tight_layout()
    return save(fig, "slide04_eda")


def chart_model_comparison() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    names = ["Dummy (majority class)"] + MODEL_ORDER
    labels = ["Dummy", "Logistic\nRegression", "Decision\nTree", "Random\nForest", "XGBoost"]
    for ax, (col, title, base) in zip(axes, [("test_average_precision", "Average precision (test)", 0),
                                             ("test_roc_auc", "ROC-AUC (test)", 0)]):
        vals = [metrics.loc[n, col] for n in names]
        colors = [h(GREY)] + [h(BLUE) if n == BEST else "#9cc3f0" for n in MODEL_ORDER]
        bars = ax.bar(range(5), vals, color=colors, width=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=12)
        ax.set_xticks(range(5), labels, fontsize=10.5); ax.set_title(title); ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(vals) * 1.17)
    fig.tight_layout()
    return save(fig, "slide07_model_comparison")


def chart_threshold() -> Path:
    t = thresholds.sort_values("threshold")
    sel = t[t.note == "selected"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(t.threshold, t.recall, color=h(ORANGE), lw=2.6, marker="o", ms=4, label="Recall (cases found)")
    ax.plot(t.threshold, t.precision, color=h(BLUE), lw=2.6, marker="o", ms=4, label="Precision")
    ax.plot(t.threshold, t.workload_share, color=h(GREY), lw=2.2, ls="--", label="Share of people flagged")
    ax.axvline(THR, color=h(INK), lw=1.2); ax.axvline(0.5, color=h(INK), lw=1.2, ls=":")
    ax.text(THR + 0.012, 1.0, f"selected {THR:.2f}", fontsize=11.5, va="top")
    ax.text(0.488, 1.0, "default 0.50", fontsize=11.5, va="top", ha="right")
    ax.scatter([THR, THR], [sel.recall, sel.precision], s=70, color=[h(ORANGE), h(BLUE)], zorder=3, edgecolor="white", linewidth=1.5)
    ax.set_xlabel("Decision threshold"); pct(ax); ax.set_ylim(0, 1.02); ax.set_xlim(0.03, 0.62)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=11); ax.set_title("Threshold chosen on training data (out-of-fold)")
    return save(fig, "slide08_threshold")


def chart_importance() -> Path:
    top = importance.head(8).iloc[::-1]
    nice = {"GenHlth": "General health", "BMI": "BMI", "Age": "Age", "HighBP": "High blood pressure",
            "HighChol": "High cholesterol", "HvyAlcoholConsump": "Heavy alcohol use", "Income": "Income", "Sex": "Sex",
            "CholCheck": "Cholesterol check", "Education": "Education"}
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.barh([nice.get(f, f) for f in top.feature], top.importance_mean, xerr=top.importance_std, color=h(BLUE), height=0.66,
            error_kw={"ecolor": h(INK), "lw": 1, "capsize": 3})
    ax.set_xlabel("Drop in average precision when shuffled"); ax.grid(axis="y", visible=False)
    ax.set_title("What the model relies on (permutation importance)")
    return save(fig, "slide08_importance")


def chart_gains() -> Path:
    colors = {"Model": h(BLUE), "BMI-based": h(AQUA), "Age-based": h(ORANGE)}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1, 1.45]})
    ax = axes[0]
    for name, color in colors.items():
        c = gains[gains.strategy == name]
        ax.plot(c.capacity, c.share_of_cases_captured, lw=2.8, color=color, label=name)
    ax.plot([0, 1], [0, 1], color=h(GREY), ls="--", lw=2, label="Random")
    ax.legend(loc="lower right", fontsize=12)
    ax.set_xlabel("Share of population prioritised"); ax.set_ylabel("Share of reported cases captured")
    ax.set_title("Cumulative gains (4,000 test records)"); pct(ax); pct(ax, "x")
    ax = axes[1]
    order = ["Model", "BMI-based", "Age-based", "Random selection"]
    caps = [0.1, 0.2, 0.3, 0.5]
    x = np.arange(len(caps))
    for i, name in enumerate(order):
        vals = [scr(name, c).share_of_cases_captured for c in caps]
        bars = ax.bar(x + (i - 1.5) * 0.21, vals, width=0.19, color=colors.get(name, h(GREY)), label=name.replace(" selection", ""))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.0%}", ha="center", fontsize=10)
    ax.set_xticks(x, [f"{c:.0%}" for c in caps]); ax.set_xlabel("Screening capacity"); pct(ax); ax.set_ylim(0, 1.05)
    ax.legend(ncols=4, loc="upper left", fontsize=11, columnspacing=1.2, handlelength=1.2)
    ax.set_title("Share of reported cases captured"); ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "slide09_screening")


def chart_fairness() -> Path:
    rows = fairness[fairness.reliable & fairness.attribute.isin(["Age", "Income", "Sex"])].copy()
    rows["label"] = rows.group.str.replace(" USD", "", regex=False)
    rows = rows.iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.3), sharey=True)
    for ax, (col, title, color) in zip(axes, [("recall", "Recall (cases found)", h(BLUE)), ("false_positive_rate", "False-positive rate", h(ORANGE))]):
        ax.barh(rows.label, rows[col], color=color, height=0.66)
        for yv, v in enumerate(rows[col]):
            ax.text(v + 0.015, yv, f"{v:.0%}", va="center", fontsize=11.5)
        ax.set_title(title); ax.set_xlim(0, 1.1); pct(ax, "x"); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, "slide11_fairness")


# --------------------------------------------------------------------------
# Slide helpers
# --------------------------------------------------------------------------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5
MARGIN = 0.6


def text_box(slide, left, top, width, height, paragraphs, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, line_spacing=1.1, space_after=6):
    """paragraphs: list of str or (str, dict) or list of runs [(text, dict), ...]."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(paragraphs if isinstance(paragraphs, list) else [paragraphs]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        runs = para if isinstance(para, list) else [para]
        for run in runs:
            text, opts = run if isinstance(run, tuple) else (run, {})
            r = p.add_run()
            r.text = text
            r.font.name = FONT
            r.font.size = Pt(opts.get("size", size))
            r.font.bold = opts.get("bold", bold)
            r.font.color.rgb = rgb(opts.get("color", color))
    return box


def bullets(slide, left, top, width, height, items, size=16, gap=9):
    """items: list of str or list-of-runs; rendered with a blue square marker."""
    paragraphs = []
    for item in items:
        runs = item if isinstance(item, list) else [item]
        paragraphs.append([("▪  ", {"color": BLUE, "bold": True})] + runs)
    return text_box(slide, left, top, width, height, paragraphs, size=size, space_after=gap, line_spacing=1.12)


def rect(slide, left, top, width, height, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height))
    s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line); s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def card(slide, left, top, width, height, value, label, value_color=BLUE, value_size=26):
    rect(slide, left, top, width, height, LIGHT)
    rect(slide, left, top, 0.07, height, value_color)
    text_box(slide, left + 0.22, top + 0.1, width - 0.3, 0.52, value, size=value_size, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text_box(slide, left + 0.22, top + 0.68, width - 0.3, height - 0.72, label, size=12, color=MID, line_spacing=1.0)


def picture(slide, path, left, top, width=None, height=None, max_w=None, max_h=None):
    from PIL import Image
    w_px, h_px = Image.open(path).size
    ratio = w_px / h_px
    if max_w and max_h:
        width, height = (max_w, max_w / ratio) if max_w / ratio <= max_h else (max_h * ratio, max_h)
        left += (max_w - width) / 2
        top += (max_h - height) / 2
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width) if width else None, Inches(height) if height else None)


def table(slide, left, top, width, rows, col_widths, font=12.5, row_h=0.36, highlight_row=None, header_fill=NAVY, header_h=None):
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(row_h * n_rows))
    tbl = shape.table
    tbl.first_row = True
    total = sum(col_widths)
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(width * cw / total)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(header_h if (i == 0 and header_h) else row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = rgb(header_fill)
            elif highlight_row is not None and i == highlight_row:
                cell.fill.fore_color.rgb = rgb("DCEBFB")
            else:
                cell.fill.fore_color.rgb = rgb("FFFFFF" if i % 2 else LIGHT)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(value).replace("\n", " ")
            r.font.name = FONT
            r.font.size = Pt(font)
            r.font.bold = i == 0 or (highlight_row is not None and i == highlight_row)
            r.font.color.rgb = rgb("FFFFFF" if i == 0 else INK)
    return shape


slide_no = 0


def new_slide(title: str, notes: str, kicker: str | None = None):
    global slide_no
    slide_no += 1
    slide = prs.slides.add_slide(BLANK)
    rect(slide, 0, 0, W, 0.14, NAVY)
    if kicker:
        text_box(slide, MARGIN, 0.38, W - 2 * MARGIN, 0.3, kicker.upper(), size=12, bold=True, color=BLUE)
    text_box(slide, MARGIN, 0.68, W - 2 * MARGIN, 0.7, title, size=27, bold=True, color=NAVY, anchor=MSO_ANCHOR.TOP)
    rect(slide, MARGIN, 1.42, 1.1, 0.05, BLUE)
    text_box(slide, MARGIN, H - 0.42, 9, 0.3, f"Diabetes Screening Prioritization Using Machine Learning  ·  {TEAM}", size=10.5, color=GREY)
    text_box(slide, W - MARGIN - 1, H - 0.42, 1, 0.3, str(slide_no), size=10.5, color=GREY, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def source_line(slide, text):
    text_box(slide, MARGIN, H - 0.78, W - 2 * MARGIN, 0.3, text, size=10.5, color=MID)


# --------------------------------------------------------------------------
# Slide 1: title
# --------------------------------------------------------------------------
slide_no += 1
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, H, NAVY)
rect(s, MARGIN, 2.05, 1.3, 0.07, BLUE)
text_box(s, MARGIN, 1.45, 11, 0.4, COURSE.upper(), size=14, bold=True, color="9CC3F0")
text_box(s, MARGIN, 2.35, 11.5, 1.8, ["Diabetes Screening Prioritization", "Using Machine Learning"], size=44, bold=True, color="FFFFFF", line_spacing=1.0, space_after=2)
text_box(s, MARGIN, 4.2, 11.5, 0.6, "Ranking who to reach first when screening capacity is limited  ·  CRISP-DM  ·  CDC BRFSS 2015", size=18, color="C9D6E8")
text_box(s, MARGIN, 5.3, 11.5, 0.5, TEAM, size=20, bold=True, color="FFFFFF")
text_box(s, MARGIN, 5.82, 11.5, 0.5, "   ·   ".join(MEMBERS), size=16, color="C9D6E8")
text_box(s, MARGIN, 6.75, 11.5, 0.3, "Research and decision-support prototype. Not a medical diagnosis tool.", size=12, color="9CC3F0")
s.notes_slide.notes_text_frame.text = (
    "[Speaker 1, about 30 seconds] Good morning. We are " + TEAM + ". Our project asks a practical question for public health "
    "departments: when you can only screen a fraction of the population for diabetes, who should you reach first? We followed "
    "CRISP-DM from business understanding through deployment, using CDC survey data from 2015. One point to keep in mind "
    "throughout: this is a prioritization prototype, not a diagnostic tool.")

# --------------------------------------------------------------------------
# Slide 2: business problem
# --------------------------------------------------------------------------
s = new_slide("Limited screening capacity: who should be reached first?",
    "[Speaker 1, about 1 minute] State and county health departments run diabetes screening with fixed budgets, limited staff and "
    "limited testing capacity. Today, outreach is usually targeted with simple rules such as age or BMI. Our business objective is "
    "to test whether a model that combines 21 routinely collected indicators can rank people better than those rules, so that the "
    "same budget reaches more people with diabetes. We set five questions: can machine learning separate the two groups, which "
    "indicators matter, which model is best, how should limited capacity be allocated, and what is the trade-off between finding "
    "cases and contacting people unnecessarily. Success is measured by average precision and recall, not accuracy, and by how many "
    "more cases we capture at a fixed screening capacity.", kicker="Business understanding")
text_box(s, MARGIN, 1.75, 5.9, 0.4, "The problem", size=17, bold=True, color=NAVY)
bullets(s, MARGIN, 2.2, 5.9, 2.2, [
    "Fixed budgets, staff and testing capacity",
    "Outreach today relies on single rules: age or BMI",
    [("Objective: ", {"bold": True}), "rank people so a fixed budget reaches more cases"],
], size=16)
text_box(s, MARGIN, 4.2, 5.9, 0.4, "Questions we answer", size=17, bold=True, color=NAVY)
bullets(s, MARGIN, 4.65, 5.9, 2.2, [
    "Can ML separate reported diabetes from no diabetes?",
    "Which indicators matter most? Which model is best?",
    "How should limited capacity be allocated, and at what cost in unnecessary outreach?",
], size=16)
text_box(s, 7.0, 1.75, 5.7, 0.4, "Who benefits", size=17, bold=True, color=NAVY)
table(s, 7.0, 2.2, 5.73, [
    ["Stakeholder", "Value"],
    ["Health departments", "Defensible targeting of a fixed budget"],
    ["Administrators", "Expected yield at each capacity level"],
    ["Community health workers", "A short, ordered outreach list"],
    ["Healthcare providers", "Referrals with a higher share of true cases"],
    ["Individuals", "Earlier contact; fair, transparent targeting"],
], [1.0, 1.55], font=12.5, row_h=0.42)
card(s, 7.0, 5.0, 2.75, 1.35, "Average precision", "Primary metric; chance level equals prevalence (0.139)", BLUE, value_size=20)
card(s, 9.98, 5.0, 2.75, 1.35, "Not accuracy", "Flagging nobody is already 86% accurate", ORANGE, value_size=20)

# --------------------------------------------------------------------------
# Slide 3: data
# --------------------------------------------------------------------------
max_gap = audit[audit.kind == "proportion"].difference.abs().max() * 100
s = new_slide("One source file, a binary target, and a 20,000-record stratified sample",
    "[Speaker 2, about 1 minute] Our data is the Diabetes Health Indicators dataset from Kaggle, derived from the CDC's 2015 BRFSS "
    "telephone survey. Kaggle offers three files. We used only the three-class file with 253,680 responses, because it is the least "
    "processed. We rejected the artificially balanced fifty-fifty file. We built a binary target: class 2, diabetes, is positive; no diabetes and prediabetes are negative. "
    "The original column was then dropped to prevent leakage. Following the professor's recommendation we drew exactly 20,000 "
    "respondents by stratified random sampling with seed 42, once, without replacement. The sample keeps the 13.9 percent positive "
    f"rate, and across 43 other proportions we compared, the largest gap from the full file is {max_gap:.2f} percentage points. "
    "The sample was then split 80/20 into 16,000 training and 4,000 test records. ",
    kicker="Data understanding")
steps = [("253,680", "survey responses\nBRFSS 2015 (3-class file)", NAVY), ("Binary target", "Diabetes_012 = 2 → 1\n0 or 1 → 0; column dropped", BLUE),
         ("20,000", "stratified sample\nrandom_state = 42", BLUE), ("16,000 / 4,000", "train / test\nstratified 80/20", NAVY)]
x0, bw, gap = MARGIN, 2.72, 0.42
for i, (big, small, color) in enumerate(steps):
    left = x0 + i * (bw + gap)
    rect(s, left, 1.8, bw, 1.45, color, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text_box(s, left + 0.1, 1.9, bw - 0.2, 0.55, big, size=24, bold=True, color="FFFFFF", align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text_box(s, left + 0.1, 2.48, bw - 0.2, 0.7, small.split("\n"), size=12.5, color="E3ECF7", align=PP_ALIGN.CENTER, space_after=0)
    if i < len(steps) - 1:
        text_box(s, left + bw, 2.15, gap, 0.7, "›", size=30, bold=True, color=BLUE, align=PP_ALIGN.CENTER)


def a(metric):
    return audit[audit.metric == metric].iloc[0]


table(s, MARGIN, 3.65, 6.3, [
    ["Characteristic", "Full file", "Sample"],
    ["Respondents", f"{a('Observations').full_dataset:,.0f}", f"{a('Observations').sample_20000:,.0f}"],
    ["Reported diabetes", f"{a('Positive class proportion').full_dataset:.2%}", f"{a('Positive class proportion').sample_20000:.2%}"],
    ["Mean BMI", f"{a('Mean BMI').full_dataset:.2f}", f"{a('Mean BMI').sample_20000:.2f}"],
    ["High blood pressure", f"{a('HighBP = 1 share').full_dataset:.1%}", f"{a('HighBP = 1 share').sample_20000:.1%}"],
    ["Male", f"{a('Male share (Sex=1)').full_dataset:.1%}", f"{a('Male share (Sex=1)').sample_20000:.1%}"],
    ["Top income band", f"{a('Income code 8 share').full_dataset:.1%}", f"{a('Income code 8 share').sample_20000:.1%}"],
], [1.5, 1, 1], font=13, row_h=0.39)
bullets(s, 7.35, 3.65, 5.4, 3.0, [
    "21 predictors: 14 binary, 4 ordinal, 3 numerical; no missing values",
    "Balanced 50/50 file rejected: it distorts precision and calibration",
    f"Largest gap across 43 compared proportions: {max_gap:.2f} percentage points",
    "Sample drawn once; saved CSV with SHA-256 checksum is the single source of truth",
], size=15.5)

# --------------------------------------------------------------------------
# Slide 4: EDA
# --------------------------------------------------------------------------
p = phase1["full_dataset_253680"]
s = new_slide("Risk factors compound: no single indicator separates the groups",
    "[Speaker 2, about 1 minute] All exploratory analysis was done on the 16,000 training records, so the test set could not "
    "influence any decision. Four patterns stand out. Self-rated general health is the strongest single signal: prevalence rises "
    "from about 2 percent among people reporting excellent health to about 38 percent for poor health. Prevalence climbs steadily "
    "with BMI, from about 6 percent at normal weight to about a third in the highest obesity class. People with high blood pressure "
    "report diabetes about four times as often as those without. We also verified all four Phase 1 "
    "findings on the full 253,680 records; every one was confirmed. The key insight for modeling: no single feature has a correlation "
    "above 0.29 with the target, and the distributions overlap heavily. So a rule based on one variable will mislabel many people. "
    "That is the case for combining indicators in a model.", kicker="Data understanding")
picture(s, chart_eda(), MARGIN, 1.7, max_w=W - 2 * MARGIN, max_h=3.25)
table(s, MARGIN, 5.15, 6.9, [
    ["Phase 1 finding", "Claim", "Full file", "Verified"],
    ["Overall prevalence", "13.9%", f"{p['Overall positive-class prevalence']:.1%}", "Yes"],
    ["Excellent vs poor health", "2.5% vs 38%", f"{p['Prevalence, GenHlth = 1 (excellent)']:.1%} vs {p['Prevalence, GenHlth = 5 (poor)']:.1%}", "Yes"],
    ["Normal BMI vs BMI 40+", "6% vs 34%", f"{p['Prevalence, normal BMI (18.5-24.9)']:.1%} vs {p['Prevalence, BMI 40+']:.1%}", "Yes"],
    ["No high BP vs high BP", "6% vs 24%", f"{p['Prevalence, HighBP = 0']:.1%} vs {p['Prevalence, HighBP = 1']:.1%}", "Yes"],
], [1.7, 1.0, 1.25, 0.7], font=12, row_h=0.32)
bullets(s, 7.9, 5.15, 4.85, 1.6, [
    "Charts use the 16,000 training records only",
    "Strongest correlation with the target is only 0.29",
    "Lower income and education: higher prevalence",
], size=14.5, gap=5)

# --------------------------------------------------------------------------
# Slide 5: preparation, imbalance, limitations
# --------------------------------------------------------------------------
none, cw = imbalance.loc["none"], imbalance.loc["class_weight"]
s = new_slide("Leakage-safe preparation; rebalancing the classes did not help",
    "[Speaker 3, about 1 minute] Data preparation had three priorities. First, no leakage: scaling, resampling, tuning, calibration "
    "and threshold selection all happen inside a pipeline fitted on training folds only. The test set was used once, at the end. "
    "Second, duplicates: about 4 percent of rows share identical answers with another row. We kept them: different people can give the same answers, and a grouped cross-validation check showed no material effect. Third, class "
    "imbalance. With 86 percent negatives, a model that flags nobody is 86 percent accurate. We compared four treatments inside the "
    "cross-validation folds. The table shows the result for XGBoost: class weighting and resampling raise recall at the default "
    "threshold, but average precision does not improve, and the Brier score nearly doubles, meaning the probabilities are no longer "
    "trustworthy. So we kept the original distribution and handled the trade-off with the decision threshold. Finally the data "
    "limitations: self-reported, from 2015, no survey weights, and the label is an existing diagnosis.",
    kicker="Data preparation")
text_box(s, MARGIN, 1.75, 5.6, 0.4, "Preparation workflow", size=17, bold=True, color=NAVY)
bullets(s, MARGIN, 2.2, 5.6, 2.6, [
    "No missing or out-of-range values; nothing imputed",
    "One Pipeline: features → scaling → (sampler) → model",
    "Scaling for logistic regression only; binary flags left as 0/1",
    "Identical rows kept (3.8% of rows); grouped-CV check: effect < 0.003",
    "Engineered features tested, kept only where CV improved",
], size=15, gap=7)
text_box(s, MARGIN, 4.95, 5.6, 0.4, "Dataset limitations", size=17, bold=True, color=NAVY)
bullets(s, MARGIN, 5.4, 5.6, 1.5, [
    "Self-reported, 2015, no survey weights",
    "Label = existing diagnosis, not future or undiagnosed diabetes",
    "Stratified sampling keeps the class ratio; it does not remove bias",
], size=15, gap=5)
text_box(s, 6.75, 1.75, 6.0, 0.4, f"Imbalance treatments on tuned {BEST} (5-fold CV)", size=17, bold=True, color=NAVY)
names = {"none": "None (original data)", "class_weight": "Class weighting", "undersample": "Random under-sampling", "oversample": "Random over-sampling"}
table(s, 6.75, 2.25, 5.98, [["Treatment", "Average\nprecision", "Recall\n@0.5", "Precision\n@0.5", "Brier\nscore"]] + [
    [names[t], f"{r.cv_ap:.3f}", f"{r.cv_recall:.2f}", f"{r.cv_precision:.2f}", f"{r.cv_brier:.3f}"] for t, r in imbalance.iterrows()
], [1.75, 1.0, 0.9, 1.05, 0.7], font=12.5, row_h=0.42, highlight_row=1, header_h=0.56)
card(s, 6.75, 4.7, 2.9, 1.3, f"{none.cv_ap:.3f} → {cw.cv_ap:.3f}", "Average precision: no gain from class weighting", BLUE)
card(s, 9.83, 4.7, 2.9, 1.3, f"{none.cv_brier:.3f} → {cw.cv_brier:.3f}", "Brier score: calibration gets much worse", ORANGE)
text_box(s, 6.75, 6.15, 5.98, 0.7, "Decision: train on the original distribution and set the operating point with the threshold.", size=14.5, bold=True, color=NAVY)

# --------------------------------------------------------------------------
# Slide 6: modeling
# --------------------------------------------------------------------------
def params_text(name):
    pr = json.loads(tuned.loc[name, "best_params"])
    if name == "Logistic Regression":
        return f"C = {pr['C']:.3f} (L2)"
    if name == "Decision Tree":
        return f"depth {pr['max_depth']}, min leaf {pr['min_samples_leaf']}"
    if name == "Random Forest":
        return f"{pr['n_estimators']} trees, depth {pr['max_depth']}, min leaf {pr['min_samples_leaf']}"
    return f"{pr['n_estimators']} trees, depth {pr['max_depth']}, rate {pr['learning_rate']:.3f}"


roles = {"Logistic Regression": "Transparent linear benchmark", "Decision Tree": "If-then rules; prone to overfit",
         "Random Forest": "Averaged trees; lower variance", "XGBoost": "Boosted trees; strongest on tabular data"}
s = new_slide("Four models, tuned with 5-fold cross-validation on the training data only",
    "[Speaker 3, about 1 minute] We implemented the four models from our proposal plus a majority-class baseline. They range from a transparent linear model to boosted trees. Every model went through the same process: a default version, a "
    "train-versus-validation check for overfitting, then a randomized search of 25 configurations with five-fold stratified "
    "cross-validation, optimizing average precision. The table shows what tuning did. The default decision tree memorised the training "
    "data, with training average precision of 1.0 and validation of about 0.2; limiting depth and leaf size fixed that. Random forest "
    "and XGBoost improved modestly. Tuning made no real difference to logistic regression, which we report as a negative result. "
    "After tuning, validation scores for three models sit within about one point of each other. All four searches together took "
    "under a minute.", kicker="Modeling")
table(s, MARGIN, 1.8, W - 2 * MARGIN, [["Model", "Why it is a candidate", "Selected hyperparameters", "CV avg. precision\nbefore → after tuning", "Train − CV gap\nafter tuning"]] + [
    [m, roles[m], params_text(m), f"{tuned.loc[m, 'cv_ap_before_tuning']:.3f} → {tuned.loc[m, 'cv_ap']:.3f}", f"{tuned.loc[m, 'train_ap'] - tuned.loc[m, 'cv_ap']:.3f}"]
    for m in MODEL_ORDER], [1.5, 2.3, 2.3, 1.7, 1.2], font=13, row_h=0.54, header_h=0.62, highlight_row=MODEL_ORDER.index(BEST) + 1)
text_box(s, MARGIN, 4.85, 5.8, 0.4, "Training methodology", size=17, bold=True, color=NAVY)
bullets(s, MARGIN, 5.28, 5.8, 1.6, [
    "RandomizedSearchCV: 25 configurations × 5 stratified folds",
    "Optimised for average precision, not accuracy",
    "Baseline: majority-class dummy (average precision 0.139)",
], size=15, gap=5)
text_box(s, 6.95, 4.85, 5.8, 0.4, "What we learned", size=17, bold=True, color=NAVY)
bullets(s, 6.95, 5.28, 5.8, 1.6, [
    "Untuned tree and forest memorise the training data (train AP 1.00)",
    "Tuning fixed overfitting; it did nothing for logistic regression",
    "All four searches finish in under one minute",
], size=15, gap=5)

# --------------------------------------------------------------------------
# Slide 7: performance and selection
# --------------------------------------------------------------------------
lr, xgb_row = metrics.loc["Logistic Regression"], metrics.loc[BEST]
s = new_slide(f"{BEST} selected on validation; three models are level on the test set",
    f"[Speaker 4, about 1 minute 15 seconds] We chose the model before looking at the test set, using a fixed rule: highest "
    f"cross-validated average precision, with ties going to the simpler model. {BEST} led with {tuned.loc[BEST, 'cv_ap']:.3f} and "
    "no simpler model was tied on a fold-by-fold comparison, so it was selected. On the untouched 4,000 test records it reaches "
    f"ROC-AUC {SEL.test_roc_auc:.3f} and average precision {SEL.test_average_precision:.3f}, three times the chance level of 0.139. "
    "We want to be transparent "
    f"about one thing: logistic regression scored {lr.test_average_precision:.3f} on the test set, slightly above XGBoost. That gap is "
    "inside the confidence interval, so the test set cannot separate them, and switching now would be choosing on the test set. Our "
    "honest conclusion is that on these 21 survey answers, a simple model is as good as a complex one. Notice also that accuracy is "
    "about 86 percent for three models, the same as the dummy. That is why accuracy was never our selection metric.",
    kicker="Evaluation")
picture(s, chart_model_comparison(), MARGIN, 1.7, max_w=6.5, max_h=3.1)
rows = [["Model", "CV AP", "Test AP", "ROC-AUC", "Accuracy\n@0.5", "Recall\n@0.5", "Train\ntime (s)"]]
for m in ["Dummy (majority class)"] + MODEL_ORDER:
    r = metrics.loc[m]
    rows.append([m.replace(" (majority class)", " baseline"), f"{r.cv_average_precision:.3f}", f"{r.test_average_precision:.3f}", f"{r.test_roc_auc:.3f}",
                 f"{r.test_accuracy:.3f}", f"{r.test_recall:.3f}", f"{r.training_time_s:.2f}"])
table(s, 7.3, 1.75, 5.43, rows, [1.75, 0.75, 0.75, 0.85, 0.9, 0.75, 0.8], font=11.5, row_h=0.41, header_h=0.56, highlight_row=1 + 1 + MODEL_ORDER.index(BEST))
card(s, MARGIN, 4.95, 2.05, 1.3, f"{SEL.test_roc_auc:.3f}", f"ROC-AUC; 95% CI {ci.loc['roc_auc', 'ci_lower']:.3f} to {ci.loc['roc_auc', 'ci_upper']:.3f}", BLUE)
card(s, MARGIN + 2.22, 4.95, 2.05, 1.3, f"{SEL.test_average_precision:.3f}", f"Average precision; 95% CI {ci.loc['average_precision', 'ci_lower']:.3f} to {ci.loc['average_precision', 'ci_upper']:.3f}", BLUE)
card(s, MARGIN + 4.44, 4.95, 2.05, 1.3, f"{SEL.test_brier:.3f}", "Brier score; calibrated without adjustment", AQUA)
bullets(s, 7.3, 4.95, 5.43, 1.8, [
    "Selected before the test set was opened; CV predicted test performance",
    f"Logistic regression's test AP ({lr.test_average_precision:.3f}) is within {BEST}'s confidence interval",
    "Accuracy ≈ 86% for three models, same as the dummy: accuracy misleads",
], size=14, gap=5)

# --------------------------------------------------------------------------
# Slide 8: threshold and explainability
# --------------------------------------------------------------------------
d = metrics.loc[BEST]
top5 = importance.head(5).feature.tolist()
s = new_slide(f"A threshold of {THR:.2f} finds 80% of cases; five indicators drive the score",
    f"[Speaker 4, about 1 minute 15 seconds] The default threshold of 0.5 is wrong for screening. With 14 percent prevalence, few "
    f"people ever reach 0.5, so the model would find only {d.test_recall:.0%} of cases. Missing a case is the costlier error here, so "
    "we set a target of 80 percent recall and chose the highest threshold that achieves it, using out-of-fold predictions on the "
    f"training data, never the test set. That threshold is {THR:.3f}. On the test set it delivered {SEL.test_recall:.1%} recall, so it "
    f"transferred as expected. The cost is precision of {SEL.test_precision:.1%}: about seven in ten people flagged do not report "
    f"diabetes, and accuracy drops from {d.test_accuracy:.0%} to {SEL.test_accuracy:.0%} while the model becomes far more useful. "
    "On explainability, permutation importance, SHAP values and logistic regression coefficients agree: general health, BMI, age, "
    "high blood pressure and high cholesterol drive the score. These are "
    "associations, not causes. ", kicker="Evaluation")
picture(s, chart_threshold(), MARGIN, 1.7, max_w=5.0, max_h=3.35)
picture(s, chart_importance(), 5.75, 1.7, max_w=4.7, max_h=3.35)
table(s, 10.6, 1.8, 2.13, [
    ["Test set", "0.50", f"{THR:.2f}"],
    ["Recall", f"{d.test_recall:.1%}", f"{SEL.test_recall:.1%}"],
    ["Precision", f"{d.test_precision:.1%}", f"{SEL.test_precision:.1%}"],
    ["Cases found", f"{int(d.tp)}", f"{int(SEL.tp)}"],
    ["Cases missed", f"{int(d.fn)}", f"{int(SEL.fn)}"],
    ["False alarms", f"{int(d.fp):,}", f"{int(SEL.fp):,}"],
    ["Accuracy", f"{d.test_accuracy:.1%}", f"{SEL.test_accuracy:.1%}"],
], [1.45, 0.75, 0.75], font=11.5, row_h=0.42)
bullets(s, MARGIN, 5.25, 6.0, 1.6, [
    "Threshold set on out-of-fold training predictions for 80% recall",
    f"Test recall {SEL.test_recall:.1%} (95% CI {ci.loc['recall', 'ci_lower']:.1%}-{ci.loc['recall', 'ci_upper']:.1%}): the threshold transferred",
    "About 7 in 10 flagged people do not report diabetes",
], size=14.5, gap=5)
bullets(s, 6.9, 5.25, 5.85, 1.6, [
    "Permutation importance, SHAP and coefficients agree on the top five",
    "Diet, smoking and healthcare access add almost nothing",
    "Importance is association, not causation",
], size=14.5, gap=5)

# --------------------------------------------------------------------------
# Slide 9: screening simulation
# --------------------------------------------------------------------------
m10, m20 = scr("Model", 0.1), scr("Model", 0.2)
b20, a20 = scr("BMI-based", 0.2), scr("Age-based", 0.2)
s = new_slide(f"At 20% capacity the model reaches {m20.share_of_cases_captured:.0%} of cases; a BMI rule reaches {b20.share_of_cases_captured:.0%}",
    "[Speaker 5, about 1 minute 15 seconds] This is the business application. Imagine a health department that covers our 4,000 test "
    "respondents and can only contact a share of them. We compare four ways of choosing whom to contact: by model score, by age, by "
    "BMI, and at random. The model's curve is above "
    f"every alternative at every capacity. With capacity for 10 percent, 400 people, the model finds {m10.cases_captured:.0f} cases, "
    f"which is {m10.lift_vs_random:.1f} times what random outreach would find. At 20 percent it reaches {m20.share_of_cases_captured:.1%} "
    f"of all cases, against {b20.share_of_cases_captured:.1%} for the BMI rule and {a20.share_of_cases_captured:.1%} for the age rule. Put "
    "differently, the BMI rule needs about 31 percent capacity to match what the model does with 20: roughly a third less outreach for "
    "the same yield. Two cautions. One caution. This is retrospective: these are people who already knew their diagnosis. It shows "
    "potential, not real-world yield for undiagnosed cases.", kicker="Business application")
picture(s, chart_gains(), MARGIN, 1.65, max_w=W - 2 * MARGIN, max_h=3.6)
card(s, MARGIN, 5.4, 2.85, 1.3, f"{m10.lift_vs_random:.1f}× random", f"At 10% capacity: {m10.cases_captured:.0f} of 557 cases found", BLUE)
card(s, MARGIN + 3.05, 5.4, 2.85, 1.3, f"{m20.share_of_cases_captured:.1%}", f"Cases reached at 20% capacity (lift {m20.lift_vs_random:.2f})", BLUE)
card(s, MARGIN + 6.1, 5.4, 2.85, 1.3, "About ⅓ less outreach", "BMI rule needs about 31% capacity to match the model at 20%", AQUA, value_size=20)
text_box(s, MARGIN + 9.2, 5.42, 2.95, 1.3, ["Retrospective simulation on already-diagnosed respondents. It does not show the model finds undiagnosed diabetes."], size=12.5, color=MID)

# --------------------------------------------------------------------------
# Slide 10: Streamlit app
# --------------------------------------------------------------------------
s = new_slide("The Streamlit app turns the model into a working decision-support tool",
    "[Speaker 5, about 1 minute; switch to the live app if possible] We deployed the model as a Streamlit application with four pages. "
    "The app loads the saved pipeline; it never retrains. Page one is an individual assessment: you enter the 21 survey answers in "
    "plain language, and it returns a prioritization score, a priority band relative to our threshold, and a chart of which answers "
    "raised or lowered the score. Page two is the population dashboard: move the capacity slider and it recalculates cases captured, "
    "precision and lift, and compares the model against the age and BMI rules. Pages three and four show model performance and limitations. Every page carries a disclaimer that this "
    "is an educational prototype and not a diagnosis. The numbers in the app are read from the files the notebook saved, so the app, "
    "the notebook and these slides always agree.", kicker="Deployment")
shots = ROOT / "reports" / "figures" / "app"
if (shots / "app_individual.png").exists():
    picture(s, shots / "app_individual.png", MARGIN, 1.7, max_w=5.95, max_h=4.1)
    picture(s, shots / "app_dashboard.png", 6.78, 1.7, max_w=5.95, max_h=4.1)
    for left in (MARGIN, 6.78):
        frame = rect(s, left, 1.7, 5.95, 4.1, "FFFFFF", line="C9D0D8"); frame.fill.background()
text_box(s, MARGIN, 5.88, 5.95, 0.36, "Page 1 · Individual assessment: score, priority band, explanation", size=12.5, bold=True, color=NAVY)
text_box(s, 6.78, 5.88, 5.95, 0.36, "Page 2 · Population dashboard: adjustable screening capacity", size=12.5, bold=True, color=NAVY)
link = [("Live app: ", {"bold": True, "color": NAVY}), (APP_URL or "[public URL to be added after deployment]", {"color": BLUE})]
if REPO_URL:
    link += [("     Code: ", {"bold": True, "color": NAVY}), (REPO_URL, {"color": BLUE})]
text_box(s, MARGIN, 6.3, W - 2 * MARGIN, 0.35, [link], size=14)
text_box(s, MARGIN, 6.65, W - 2 * MARGIN, 0.3, "Also: Page 3 · Model performance   |   Page 4 · About and limitations   |   Loads the saved pipeline; never retrains", size=12, color=MID)

# --------------------------------------------------------------------------
# Slide 11: ethics, limitations, conclusion
# --------------------------------------------------------------------------
f = fairness.set_index("group")
s = new_slide("Useful for prioritising outreach, with clear limits and safeguards",
    "[Speaker 1, about 1 minute 15 seconds] To close: ethics, limitations and recommendations. We audited the model across age, sex, "
    f"income, education and healthcare access. With one threshold for everyone, recall is {f.loc['65+', 'recall']:.0%} for people 65 "
    f"and over but only {f.loc['18-49', 'recall']:.0%} for people under 50, so younger adults with diabetes are under-identified. Older "
    "and lower-income groups are flagged more often, including more false positives. The main limitations: the label is "
    "an existing self-reported diagnosis from 2015, so we have not shown the model finds undiagnosed diabetes; the data is "
    "cross-sectional, so nothing here is causal; and it is not clinically validated. Our recommendations: use the score only to "
    "offer screening, with a health worker deciding; add safeguards for under-50s; validate on current local data with lab results "
    "before any real use. In conclusion, a model combining 21 survey answers ranks people clearly better than age or BMI rules, and "
    "the choice of threshold matters more than the choice of algorithm. Thank you. We welcome your questions.",
    kicker="Ethics, limitations and conclusion")
text_box(s, MARGIN, 1.72, 4.9, 0.4, f"Fairness audit at threshold {THR:.2f} (test set)", size=16, bold=True, color=NAVY)
picture(s, chart_fairness(), MARGIN, 2.12, max_w=4.9, max_h=2.85)
text_box(s, MARGIN, 5.02, 4.9, 0.7, "Groups with at least 200 people and 30 cases. One threshold under-identifies adults under 50.", size=12, color=MID)
text_box(s, 5.85, 1.72, 3.4, 0.4, "Limitations", size=16, bold=True, color=NAVY)
bullets(s, 5.85, 2.15, 3.4, 3.0, [
    "Label is an existing, self-reported diagnosis",
    "Cannot claim detection of undiagnosed or future diabetes",
    "2015 data, unweighted; not national prevalence",
    "Associations only; not clinically validated",
], size=13.5, gap=6)
text_box(s, 9.5, 1.72, 3.25, 0.4, "Recommendations", size=16, bold=True, color=NAVY)
bullets(s, 9.5, 2.15, 3.25, 3.0, [
    "Use only to offer screening; a health worker decides",
    "Safeguards for under-50s; monitor subgroup error rates",
    "Validate on current local data with lab results",
    "Never for insurance, employment or eligibility",
], size=13.5, gap=6)
rect(s, MARGIN, 5.6, W - 2 * MARGIN, 1.2, NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text_box(s, MARGIN + 0.3, 5.68, W - 2 * MARGIN - 0.6, 1.05, [
    [("Conclusion  ", {"bold": True, "color": "9CC3F0", "size": 14})],
    [(f"Combining 21 survey indicators ranks people far better than age or BMI rules (ROC-AUC {SEL.test_roc_auc:.2f}; "
      f"{m20.share_of_cases_captured:.0%} of cases reached with 20% capacity). The threshold choice matters more than the algorithm.", {"color": "FFFFFF", "size": 15.5, "bold": True})],
], anchor=MSO_ANCHOR.MIDDLE, space_after=2)

OUT.parent.mkdir(exist_ok=True)
prs.save(OUT)
print(f"Saved {OUT.relative_to(ROOT)} with {len(prs.slides)} slides")
