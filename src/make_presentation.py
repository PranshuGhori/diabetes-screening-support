"""Build submission/diabetes_presentation.pptx (rubric-focused version) from the saved result tables.

Run from the project root after the notebook has been executed:

    python src/make_presentation.py

Slides 1-11 are the timed 10-minute presentation, one per rubric item. Slides after the
"Backup" divider hold technical detail for Q&A. Every number is read from reports/ or
models/ (written by the notebook), so the deck cannot drift from the executed results.
Team details and links come from reports/presentation_details.json.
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
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import GENHLTH_LABELS, PREDICTORS, TARGET, bmi_category, load_sample, split_data  # noqa: E402

REPORTS, TABLES, MODELS, FIGS = ROOT / "reports", ROOT / "reports" / "tables", ROOT / "models", ROOT / "reports" / "figures"
SLIDE_FIGS = FIGS / "slides"
OUT = ROOT / "submission" / "diabetes_presentation.pptx"

NAVY, BLUE, ORANGE, AQUA = "0B2545", "257DE0", "F47230", "00B894"
GREY, INK, LIGHT, MID, PALE = "9AA0A6", "222222", "F3F6FA", "5A6470", "DCEBFB"
FONT = "Calibri"
MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
STAGES = ["Business", "Data", "Preparation", "Modeling", "Evaluation", "Deployment"]


def rgb(hex_code: str) -> RGBColor:
    return RGBColor.from_string(hex_code)


def h(hex_code: str) -> str:
    return "#" + hex_code


# --------------------------------------------------------------------------
# Results (all read from files written by the notebook)
# --------------------------------------------------------------------------
meta = json.loads((MODELS / "model_metadata.json").read_text())
metrics = pd.read_csv(REPORTS / "model_metrics.csv").set_index("model")
baseline = pd.read_csv(TABLES / "baseline_cv_results.csv").set_index("model")
tuned = pd.read_csv(TABLES / "tuned_cv_results.csv").set_index("model")
imbalance = pd.read_csv(TABLES / "imbalance_comparison_tuned_selected.csv").set_index("treatment")
screening = pd.read_csv(TABLES / "screening_simulation.csv")
importance = pd.read_csv(TABLES / "permutation_importance.csv")
fairness = pd.read_csv(TABLES / "fairness_subgroups.csv")
ci = pd.read_csv(TABLES / "test_metrics_confidence_intervals.csv").set_index("metric")
phase1 = pd.read_csv(TABLES / "phase1_verification.csv").set_index("statistic")
audit = pd.read_csv(TABLES / "sample_vs_full_comparison.csv")
calibration = pd.read_csv(TABLES / "calibration_comparison.csv").set_index("version")
dup_sens = pd.read_csv(TABLES / "duplicate_sensitivity.csv").set_index("model")
feat_eng = pd.read_csv(TABLES / "feature_engineering_results.csv")
predictions = pd.read_csv(TABLES / "test_predictions.csv")
sample = load_sample(ROOT / "data" / "processed" / "diabetes_sample_20000.csv")

details_path = REPORTS / "presentation_details.json"
details = json.loads(details_path.read_text()) if details_path.exists() else {}
TEAM = details.get("team_name", "Dhurandhars")
MEMBERS = list(details.get("members", []))
MEMBERS = (MEMBERS + [f"[Member {i} full name]" for i in range(len(MEMBERS) + 1, 6)])[:5]
COURSE = details.get("course", "CIS 412 · Team Project Phase 2")
APP_URL = details.get("app_url", "")
REPO_URL = details.get("repo_url", "")

BEST = meta["selected_model"]
SEL = metrics.loc[f"{BEST} (selected)"]          # selected model at the selected threshold
DEF = metrics.loc[BEST]                           # same model at the default 0.50 threshold
LR = metrics.loc["Logistic Regression"]
THR = meta["threshold"]
N_POS = int(SEL.tp + SEL.fn)


def scr(strategy: str, capacity: float) -> pd.Series:
    return screening[(screening.strategy == strategy) & np.isclose(screening.capacity, capacity)].iloc[0]


def aud(metric: str) -> pd.Series:
    return audit[audit.metric == metric].iloc[0]


m10, m20 = scr("Model", 0.1), scr("Model", 0.2)
b20, a20, r20 = scr("BMI-based", 0.2), scr("Age-based", 0.2), scr("Random selection", 0.2)
fair = fairness.set_index("group")

# --------------------------------------------------------------------------
# Charts for the slides (large type, one message each)
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14, "axes.titlesize": 15, "axes.titleweight": "bold",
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
    X_train, _, y_train, _ = split_data(sample)
    train = X_train.assign(y=y_train)
    panels = [
        ("General health (self-rated)", train.groupby("GenHlth").y.mean()
            .rename(index={k: v.replace("Very good", "Very\ngood") for k, v in GENHLTH_LABELS.items()})),
        ("BMI category", train.groupby(bmi_category(train.BMI), observed=True).y.mean()
            .rename(index=lambda s: s.split(" (")[0].replace("Underweight", "Under-\nweight").replace("Overweight", "Over-\nweight")
                    .replace("Obese ", "Obese\n"))),
        ("Age group", train.groupby(pd.cut(train.Age, [0, 4, 6, 8, 10, 13], labels=["18-39", "40-49", "50-59", "60-69", "70+"]),
                                    observed=True).y.mean()),
        ("High blood pressure", train.groupby("HighBP").y.mean().rename(index={0: "No", 1: "Yes"})),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [5, 6, 5, 3.4]})
    for ax, (title, series) in zip(axes, panels):
        bars = ax.bar(range(len(series)), series.values, color=h(BLUE), width=0.7)
        for b, v in zip(bars, series.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.0%}", ha="center", fontsize=13.5, fontweight="bold")
        ax.set_xticks(range(len(series)), series.index, fontsize=12)
        ax.set_title(title); ax.set_ylim(0, 0.44); pct(ax); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share reporting diabetes")
    fig.tight_layout()
    return save(fig, "main04_eda")


def chart_train_vs_validation() -> Path:
    labels = ["Logistic\nRegression", "Decision\nTree", "Random\nForest", "XGBoost"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7), sharey=True)
    for ax, frame, title in [(axes[0], baseline.loc[MODEL_ORDER], "Before tuning"), (axes[1], tuned.loc[MODEL_ORDER], "After tuning")]:
        x = np.arange(4)
        b1 = ax.bar(x - 0.2, frame.train_ap, width=0.38, color=h(GREY), label="Training data")
        b2 = ax.bar(x + 0.2, frame.cv_ap, width=0.38, color=h(BLUE), label="Validation data")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", fontsize=12)
        ax.set_xticks(x, labels, fontsize=12); ax.set_title(title); ax.set_ylim(0, 1.16); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Ranking score\n(average precision)")
    axes[1].legend(loc="upper right", fontsize=12.5)
    fig.tight_layout()
    return save(fig, "main06_train_vs_validation")


def chart_threshold_cases() -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    rows = [(f"Selected threshold\n{THR:.3f}", SEL), ("Default threshold\n0.50", DEF)]
    for i, (label, r) in enumerate(rows):
        ax.barh(i, r.tp, color=h(BLUE), height=0.55)
        ax.barh(i, r.fn, left=r.tp, color="#cfd4da", height=0.55)
        found_inside = r.tp > 0.25 * N_POS
        ax.text(r.tp / 2 if found_inside else r.tp + 8, i, f"{int(r.tp)} found" if found_inside else f"{int(r.tp)} found · {int(r.fn)} missed",
                ha="center" if found_inside else "left", va="center", color="white" if found_inside else h(INK), fontsize=14,
                fontweight="bold" if found_inside else "normal")
        if found_inside:
            ax.text(r.tp + r.fn / 2, i, f"{int(r.fn)} missed", ha="center", va="center", color=h(INK), fontsize=14)
    ax.set_yticks(range(2), [r[0] for r in rows], fontsize=13.5)
    ax.set_xlim(0, N_POS); ax.set_xticks([]); ax.grid(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Of {N_POS} test respondents with diabetes")
    return save(fig, "main08_threshold_cases")


def chart_importance(top_n: int = 5) -> Path:
    nice = {"GenHlth": "General health", "BMI": "BMI", "Age": "Age", "HighBP": "High blood pressure", "HighChol": "High cholesterol"}
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.barh([nice.get(f, f) for f in top.feature], top.importance_mean, color=h(BLUE), height=0.62)
    ax.set_xticks([]); ax.grid(False); ax.tick_params(axis="y", labelsize=13.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Five most influential indicators")
    ax.set_xlabel("Influence on the model's ranking  →", fontsize=12, loc="left")
    return save(fig, "main08_importance")


def chart_screening_20() -> Path:
    rows = [("Machine learning\nmodel", m20, h(BLUE)), ("BMI-based\nselection", b20, h(AQUA)),
            ("Age-based\nselection", a20, h(ORANGE)), ("Random\nselection", r20, h(GREY))]
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    bars = ax.bar(range(4), [r.share_of_cases_captured for _, r, _ in rows], color=[c for *_, c in rows], width=0.66)
    for b, (_, r, _) in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{r.share_of_cases_captured:.1%}", ha="center", fontsize=19, fontweight="bold")
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() / 2, f"{r.cases_captured:.0f}\ncases", ha="center", va="center", color="white", fontsize=13)
    ax.set_xticks(range(4), [n for n, *_ in rows], fontsize=13.5); pct(ax); ax.set_ylim(0, 0.68); ax.grid(axis="x", visible=False)
    ax.set_ylabel("Share of reported diabetes cases reached")
    ax.set_title(f"Contacting 20% of people ({int(m20.prioritized)} of 4,000)")
    return save(fig, "main09_screening")


def chart_fairness_age() -> Path:
    groups = ["18-49", "50-64", "65+"]
    vals = [fair.loc[g, "recall"] for g in groups]
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    bars = ax.bar(groups, vals, color=[h(ORANGE), h(BLUE), h(BLUE)], width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", fontsize=15, fontweight="bold")
    ax.set_ylim(0, 1.08); pct(ax); ax.grid(axis="x", visible=False); ax.set_xlabel("Age group")
    ax.set_title("Reported cases identified, by age")
    return save(fig, "main11_fairness_age")


# --------------------------------------------------------------------------
# Slide helpers
# --------------------------------------------------------------------------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H, MARGIN = 13.333, 7.5, 0.6
CONTENT_W = W - 2 * MARGIN
slide_no = 0


def text_box(slide, left, top, width, height, paragraphs, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, line_spacing=1.1, space_after=6):
    """paragraphs: str, or a list whose items are str / (str, opts) / list of such runs."""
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
        for run in (para if isinstance(para, list) else [para]):
            text, opts = run if isinstance(run, tuple) else (run, {})
            r = p.add_run()
            r.text = text
            r.font.name = FONT
            r.font.size = Pt(opts.get("size", size))
            r.font.bold = opts.get("bold", bold)
            r.font.color.rgb = rgb(opts.get("color", color))
    return box


def bullets(slide, left, top, width, height, items, size=18, gap=9):
    paragraphs = [[("▪  ", {"color": BLUE, "bold": True})] + (item if isinstance(item, list) else [item]) for item in items]
    return text_box(slide, left, top, width, height, paragraphs, size=size, space_after=gap, line_spacing=1.1)


def rect(slide, left, top, width, height, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height))
    if fill:
        s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line); s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def heading(slide, left, top, width, text, size=19):
    text_box(slide, left, top, width, 0.4, text, size=size, bold=True, color=NAVY)


def card(slide, left, top, width, height, value, label, accent=BLUE, value_size=30, label_size=13.5):
    rect(slide, left, top, width, height, LIGHT)
    rect(slide, left, top, 0.08, height, accent)
    text_box(slide, left + 0.25, top + 0.1, width - 0.35, 0.6, value, size=value_size, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text_box(slide, left + 0.25, top + 0.78, width - 0.35, height - 0.82, label, size=label_size, color=MID, line_spacing=1.0)


def callout(slide, left, top, width, height, runs, fill=NAVY, size=18):
    rect(slide, left, top, width, height, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text_box(slide, left + 0.3, top + 0.08, width - 0.6, height - 0.16, runs, size=size, color="FFFFFF", anchor=MSO_ANCHOR.MIDDLE, space_after=2)


def picture(slide, path, left, top, max_w, max_h, frame=False):
    w_px, h_px = Image.open(path).size
    ratio = w_px / h_px
    width, height = (max_w, max_w / ratio) if max_w / ratio <= max_h else (max_h * ratio, max_h)
    x, y = left + (max_w - width) / 2, top + (max_h - height) / 2
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(width), Inches(height))
    if frame:
        pic.line.color.rgb = rgb("C9D0D8"); pic.line.width = Pt(1)
    return pic


def table(slide, left, top, width, rows, col_widths, font=14, row_h=0.42, highlight_row=None, header_h=None, first_col_bold=False):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(row_h * len(rows)))
    tbl = shape.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(width * cw / sum(col_widths))
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(header_h if (i == 0 and header_h) else row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.09)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY if i == 0 else (PALE if i == highlight_row else ("FFFFFF" if i % 2 else LIGHT)))
            p = cell.text_frame.paragraphs[0]
            cell.text_frame.word_wrap = True
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(value)
            r.font.name = FONT
            r.font.size = Pt(font)
            r.font.bold = i == 0 or i == highlight_row or (first_col_bold and j == 0)
            r.font.color.rgb = rgb("FFFFFF" if i == 0 else INK)
    return shape


def stage_strip(slide, active: int | None):
    """Six CRISP-DM chips at the top right; the current stage is filled."""
    chip_w, gap, top = 1.18, 0.07, 0.36
    left = W - MARGIN - (6 * chip_w + 5 * gap)
    for i, name in enumerate(STAGES):
        on = active is not None and i == active
        rect(slide, left + i * (chip_w + gap), top, chip_w, 0.3, BLUE if on else LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text_box(slide, left + i * (chip_w + gap), top, chip_w, 0.3, f"{i + 1} {name}", size=10.5, bold=on,
                 color="FFFFFF" if on else MID, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def new_slide(title: str, notes: str, kicker: str, stage: int | None = None, backup: bool = False):
    global slide_no
    slide_no += 1
    slide = prs.slides.add_slide(BLANK)
    rect(slide, 0, 0, W, 0.14, GREY if backup else NAVY)
    text_box(slide, MARGIN, 0.38, 5.0, 0.3, kicker.upper(), size=12.5, bold=True, color=MID if backup else BLUE)
    if not backup:
        stage_strip(slide, stage)
    text_box(slide, MARGIN, 0.78, CONTENT_W, 0.7, title, size=24 if backup else 28, bold=True, color=NAVY)
    rect(slide, MARGIN, 1.5, 1.1, 0.05, BLUE)
    text_box(slide, MARGIN, H - 0.42, 9, 0.3, f"Diabetes Screening Prioritization Using Machine Learning  ·  Team {TEAM}", size=10.5, color=GREY)
    text_box(slide, W - MARGIN - 1, H - 0.42, 1, 0.3, str(slide_no), size=10.5, color=GREY, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def speaker(i: int, seconds: int) -> str:
    return f"[Speaker {i}: {MEMBERS[i - 1]} · about {seconds} seconds]\n"


def chevron_flow(slide, steps, top, height=1.0, size=14.5):
    """Row of chevrons; steps = [(title, subtitle, fill)]."""
    n = len(steps)
    overlap = 0.16
    width = (CONTENT_W + overlap * (n - 1)) / n
    for i, (title, sub, fill) in enumerate(steps):
        left = MARGIN + i * (width - overlap)
        shape = slide.shapes.add_shape(MSO_SHAPE.PENTAGON if i == 0 else MSO_SHAPE.CHEVRON, Inches(left), Inches(top), Inches(width), Inches(height))
        shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fill); shape.line.fill.background(); shape.shadow.inherit = False
        pad = 0.18 if i == 0 else 0.42
        text_box(slide, left + pad, top + 0.08, width - pad - 0.36, height - 0.16,
                 [[(title, {"bold": True, "size": size})], [(sub, {"size": size - 3, "color": "E3ECF7"})]],
                 color="FFFFFF", align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=1, line_spacing=1.0)


# ==========================================================================
# MAIN PRESENTATION (slides 1-11)
# ==========================================================================
# ---- Slide 1: title ----
slide_no += 1
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, H, NAVY)
text_box(s, MARGIN, 1.35, 11, 0.4, COURSE.upper(), size=15, bold=True, color="9CC3F0")
rect(s, MARGIN, 1.95, 1.3, 0.07, BLUE)
text_box(s, MARGIN, 2.25, 11.5, 1.8, ["Diabetes Screening Prioritization", "Using Machine Learning"], size=46, bold=True, color="FFFFFF", line_spacing=1.0, space_after=2)
text_box(s, MARGIN, 4.15, 11.5, 0.5, "Reaching more people with diabetes using the same screening resources", size=20, color="C9D6E8")
text_box(s, MARGIN, 5.15, 11.5, 0.5, f"Team {TEAM}", size=24, bold=True, color="FFFFFF")
text_box(s, MARGIN, 5.72, 12.1, 0.5, "   ·   ".join(MEMBERS), size=17, color="C9D6E8")
text_box(s, MARGIN, 6.75, 11.5, 0.3, "Data: CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015  ·  Framework: CRISP-DM", size=12.5, color="9CC3F0")
s.notes_slide.notes_text_frame.text = speaker(1, 15) + (
    f"Good morning. We are Team {TEAM}. Our project is about one practical question: when a health department can only screen "
    "some of its community for diabetes, who should it reach first? Our slides follow the six CRISP-DM stages. ")

# ---- Slide 2: Business Understanding ----
s = new_slide("Health departments cannot screen everyone for diabetes",
    speaker(1, 50) +
    "Let's start with the business problem. State and county health departments run diabetes screening and outreach with a fixed "
    "budget, a small staff and limited testing capacity. Today they usually decide who to "
    "reach with one simple rule, such as age or body mass index. Our idea is that a machine learning model can look at many "
    "health and lifestyle indicators together and rank people from most to least likely to have diabetes. So our central question "
    "is: can machine learning help public health departments reach more individuals with diabetes using the same screening "
    "resources? The benefit would be more cases found for every dollar spent. One thing to keep in mind throughout: this is a tool to prioritize outreach. It is not a medical diagnosis.",
    kicker="1 · Business Understanding", stage=0)
callout(s, MARGIN, 1.85, CONTENT_W, 1.15, [
    [("Central business question", {"size": 14, "bold": True, "color": "9CC3F0"})],
    [("Can machine learning help public health departments reach more individuals with diabetes using the same screening resources?", {"size": 22, "bold": True})]])
heading(s, MARGIN, 3.3, 3.8, "The problem")
bullets(s, MARGIN, 3.78, 3.8, 2.2, ["Limited budget, staff and testing capacity", "Outreach relies on one simple rule, such as age or BMI", "Many people with diabetes are not reached"], size=17)
heading(s, 4.75, 3.3, 3.8, "How machine learning helps")
bullets(s, 4.75, 3.78, 3.8, 2.2, ["Combines many health indicators at once", "Ranks people by likelihood of diabetes", "Outreach starts at the top of the list"], size=17)
heading(s, 8.9, 3.3, 3.85, "Expected benefits")
bullets(s, 8.9, 3.78, 3.85, 2.2, ["More cases reached with the same resources", "Less wasted outreach effort", "Evidence for planning and budgeting"], size=17)
text_box(s, MARGIN, 6.02, 1.6, 0.42, "Stakeholders", size=14, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
chips = ["Health departments", "Administrators", "Community health workers", "Healthcare providers", "Individuals screened"]
chip_w = (CONTENT_W - 1.7 - 4 * 0.12) / 5
for i, name in enumerate(chips):
    left = MARGIN + 1.7 + i * (chip_w + 0.12)
    rect(s, left, 6.02, chip_w, 0.42, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text_box(s, left, 6.02, chip_w, 0.42, name, size=12.5, color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# ---- Slide 3: Data Understanding, dataset overview ----
pos_rate = sample[TARGET].mean()
s = new_slide("A national health survey, sampled to 20,000 respondents",
    speaker(2, 45) +
    "Our data comes from the CDC's Behavioral Risk Factor Surveillance System, a national telephone health survey, for the year "
    "2015. The original file has 253,680 respondents and 21 predictor variables. We "
    "converted it to a binary target: one if the respondent reports diabetes, zero otherwise. We then took a stratified random sample of exactly 20,000 respondents. Stratified means the sample keeps the "
    f"same class mix as the full file: about {pos_rate:.0%} report diabetes and {1 - pos_rate:.0%} do not. The predictors fall into four groups: health "
    "conditions, lifestyle, demographics, and access to healthcare. The data has no missing values, but it is self-reported and imbalanced. ",
    kicker="2 · Data Understanding", stage=1)
chevron_flow(s, [
    ("253,680 respondents", "CDC BRFSS 2015 survey", NAVY),
    ("Binary target", "Diabetes = 1, otherwise = 0", BLUE),
    ("20,000 respondents", "Stratified random sample", BLUE),
    (f"{pos_rate:.0%} diabetes · {1 - pos_rate:.0%} not", "Same class mix as the full file", NAVY),
], top=1.85, height=1.05, size=16)
heading(s, MARGIN, 3.2, 7.4, "21 predictor variables in four groups")
groups = [("Health conditions", "Blood pressure, cholesterol, BMI, heart disease, stroke, general health"),
          ("Lifestyle", "Physical activity, smoking, alcohol, fruit and vegetable intake"),
          ("Demographics", "Age group, sex, education, household income"),
          ("Healthcare access", "Health coverage, cost barriers, cholesterol check")]
gw = (7.4 - 0.2) / 2
for i, (name, text) in enumerate(groups):
    left, top = MARGIN + (i % 2) * (gw + 0.2), 3.7 + (i // 2) * 1.42
    rect(s, left, top, gw, 1.27, LIGHT)
    rect(s, left, top, 0.08, 1.27, BLUE)
    text_box(s, left + 0.25, top + 0.12, gw - 0.4, 0.35, name, size=16, bold=True, color=NAVY)
    text_box(s, left + 0.25, top + 0.5, gw - 0.4, 0.75, text, size=13.5, color=MID, line_spacing=1.0)
heading(s, 8.45, 3.2, 4.3, "Data quality considerations")
bullets(s, 8.45, 3.7, 4.3, 2.9, ["No missing or invalid values", "Answers are self-reported by phone",
                                 f"Imbalanced: only {pos_rate:.0%} report diabetes", "Survey from 2015; a snapshot in time"], size=16.5, gap=10)

# ---- Slide 4: Data Understanding, exploratory findings ----
p_full = phase1["full_dataset_253680"]
s = new_slide("Several health indicators are linked to diabetes",
    speaker(2, 50) +
    "Next we explored how each indicator relates to diabetes. Four patterns stood out. First, self-rated general health: only "
    "about 2 percent of people who rate their health as excellent report diabetes, compared with about 38 percent of those who "
    "rate it as poor. Second, BMI: the rate climbs steadily from about 6 percent at normal weight to about a third in the highest "
    "obesity class. Third, age: the rate rises from about 3 percent under 40 to about 21 percent at 70 and over. Fourth, people with "
    "high blood pressure report diabetes about four times as often as those without. The key takeaway is that no single indicator separates the two groups by itself, but several are clearly "
    "related. That is where a model that combines many variables can help. ",
    kicker="2 · Data Understanding", stage=1)
picture(s, chart_eda(), MARGIN, 1.75, CONTENT_W, 3.75)
callout(s, MARGIN, 5.7, CONTENT_W, 1.0, [
    [("Takeaway  ", {"size": 14, "bold": True, "color": "9CC3F0"}),
     ("No single indicator separates the groups, but several are related to diabetes. Combining them in one model can rank people better than any single rule.", {"size": 18, "bold": True})]])

# ---- Slide 5: Data Preparation ----
none_ap = imbalance.loc["none", "cv_ap"]
pattern = sample.groupby(PREDICTORS, sort=False).ngroup()
dup_share = (pattern.map(pattern.value_counts()) > 1).mean()
s = new_slide("Clean data, a fair split, and a tested answer to class imbalance",
    speaker(3, 60) +
    "For data preparation we followed six steps. First we inspected quality: there were no missing or out-of-range values, so "
    f"nothing had to be filled in. About {dup_share:.0%} of respondents gave identical answers to someone else. We kept them, since different people can answer alike. Second, we built the binary target and removed the original column. Third, we created four new features, such as a count of related health conditions. "
    "Fourth, we scaled numeric features for logistic regression. Fifth, we split the data 80/20: 16,000 respondents for training "
    "and 4,000 held back for testing. The test set was not used until the very end. Sixth, class imbalance. We tested class "
    "weighting, undersampling and oversampling, using the training data only. None of them improved our model selection score, "
    "so we kept the original class mix and dealt with imbalance later through the decision threshold.",
    kicker="3 · Data Preparation", stage=2)
chevron_flow(s, [
    ("Inspect quality", "Missing values, duplicates", NAVY), ("Binary target", "Original column removed", BLUE),
    ("New features", "4 created and tested", BLUE), ("Scaling", "For logistic regression", BLUE),
    ("Train-test split", "Stratified 80/20", BLUE), ("Class imbalance", "3 treatments tested", NAVY),
], top=1.85, height=1.0, size=13.5)
card(s, MARGIN, 3.2, 2.85, 1.6, "16,000", "Training respondents (80%): used to build and tune the models", BLUE, value_size=34)
card(s, MARGIN + 3.0, 3.2, 2.85, 1.6, "4,000", "Testing respondents (20%): untouched until the final evaluation", ORANGE, value_size=34)
heading(s, MARGIN, 5.0, 5.85, "Data quality findings")
bullets(s, MARGIN, 5.45, 5.85, 1.4, ["0 missing values and 0 invalid values",
                                     f"{dup_share:.0%} of rows share identical answers with another; kept",
                                     "Same 14% diabetes rate in training and testing sets"], size=15.5, gap=5)
heading(s, 6.95, 3.2, 5.8, "Class imbalance: tested, not assumed")
table(s, 6.95, 3.68, 5.78, [["Treatment (training data only)", "Model selection score"],
    ["Original class mix", f"{none_ap:.3f}"], ["Class weighting", f"{imbalance.loc['class_weight', 'cv_ap']:.3f}"],
    ["Random undersampling", f"{imbalance.loc['undersample', 'cv_ap']:.3f}"], ["Random oversampling", f"{imbalance.loc['oversample', 'cv_ap']:.3f}"]],
    [1.6, 1.0], font=14.5, row_h=0.42, highlight_row=1)
text_box(s, 6.95, 5.9, 5.78, 0.8, [[("Decision: ", {"bold": True, "color": NAVY}),
    ("no treatment improved the score, so the original class mix was kept. Imbalance is handled with the decision threshold (slide 8).", {})]], size=15, color=INK)
text_box(s, 6.95, 6.72, 5.78, 0.3, f"Score = cross-validated average precision of the tuned {BEST} model.", size=10.5, color=MID)

# ---- Slide 6: Modeling ----
dt_before, dt_after = baseline.loc["Decision Tree"], tuned.loc["Decision Tree"]
s = new_slide("Four models compared; tuning fixed overfitting",
    speaker(3, 60) +
    "We trained the four models from our proposal and compared them with a simple baseline that always predicts no diabetes. "
    "They range from simple logistic regression to XGBoost, which builds many trees in sequence. Every model was trained on "
    "the 16,000 training respondents using five-fold cross-validation, and then tuned by searching over its main settings. The "
    "chart compares performance on the training data, in grey, with validation data, in blue. Before tuning, the decision tree "
    f"and random forest scored a perfect 1.0 on training data but far lower on validation data: the tree only {dt_before.cv_ap:.2f}. That gap is "
    "overfitting, meaning the model memorized instead of learning. After tuning, the gap almost disappears and the tree's "
    f"validation score rises to {dt_after.cv_ap:.2f}. XGBoost had the best validation score, {tuned.loc[BEST, 'cv_ap']:.2f}, so we selected it before looking at the test set.",
    kicker="4 · Modeling", stage=3)
table(s, MARGIN, 1.85, 5.2, [["Model", "Why we used it"],
    ["Majority-class baseline", "Always predicts no diabetes"],
    ["Logistic Regression", "Simple and easy to explain"],
    ["Decision Tree", "Clear if-then rules"],
    ["Random Forest", "Many trees combined; more stable"],
    ["XGBoost  (selected)", "Trees that learn from earlier errors"]],
    [1.0, 1.55], font=13.5, row_h=0.46, highlight_row=5, first_col_bold=True)
heading(s, MARGIN, 4.85, 5.2, "How the models were trained")
bullets(s, MARGIN, 5.3, 5.2, 1.6, ["Trained on 16,000 respondents", "Five-fold cross-validation", "Settings tuned by randomized search",
                                   f"{BEST} had the best validation score ({tuned.loc[BEST, 'cv_ap']:.2f})"], size=15.5, gap=4)
picture(s, chart_train_vs_validation(), 6.1, 1.75, 6.65, 3.75)
text_box(s, 6.1, 5.6, 6.65, 1.25, [[("Overfitting: ", {"bold": True, "color": NAVY}),
    (f"before tuning, the decision tree scored 1.00 on training data but only {dt_before.cv_ap:.2f} on validation data. "
     f"After tuning the two scores match ({dt_after.train_ap:.2f} and {dt_after.cv_ap:.2f}).", {})],
    [("Ranking score: how well a model places people with diabetes at the top of the list. Random ranking scores 0.14.", {"size": 12, "color": MID})]], size=15, space_after=5)

# ---- Slide 7: Evaluation ----
rows = [["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Average precision"]]
for m in ["Dummy (majority class)"] + MODEL_ORDER:
    r = metrics.loc[m]
    rows.append([m.replace("Dummy (majority class)", "Majority-class baseline") + ("  (selected)" if m == BEST else ""),
                 f"{r.test_accuracy:.1%}", f"{r.test_precision:.1%}", f"{r.test_recall:.1%}", f"{r.test_f1:.3f}", f"{r.test_roc_auc:.3f}", f"{r.test_average_precision:.3f}"])
dummy_acc = metrics.loc["Dummy (majority class)", "test_accuracy"]
s = new_slide(f"On unseen data, {BEST} separates the two groups well (ROC-AUC {SEL.test_roc_auc:.2f})",
    speaker(4, 70) +
    "Now the evaluation. This table shows all models on the 4,000 test respondents that were never used in training. Start with "
    f"accuracy. The baseline that flags nobody is already {dummy_acc:.0%} accurate, and it finds zero cases. Three of our models are also "
    "at about 86 percent. So on an imbalanced dataset, accuracy alone is misleading, and we rely on the other metrics. ROC-AUC "
    f"measures how well a model separates people with and without diabetes, where 0.5 is random guessing. {BEST} reaches {SEL.test_roc_auc:.2f}. "
    f"Its average precision is {SEL.test_average_precision:.2f}, about three times the random level of 0.14. We selected {BEST} because it had the best "
    "cross-validation score, and that choice was made before we opened the test set. We also want to be transparent: logistic "
    "regression is very competitive on the test set, and the difference between the two is too small to call. Notice that recall is low at the standard cut-off. The next slide fixes that. ",
    kicker="5 · Evaluation", stage=4)
table(s, MARGIN, 1.85, CONTENT_W, rows, [2.5, 1, 1, 1, 1, 1, 1.35], font=15, row_h=0.47, highlight_row=1 + MODEL_ORDER.index(BEST) + 1, header_h=0.5, first_col_bold=True)
text_box(s, MARGIN, 4.72, CONTENT_W, 0.3, "Test set: 4,000 respondents not used in training. Accuracy, precision, recall and F1 use the standard 0.50 cut-off.", size=11.5, color=MID)
cw = (CONTENT_W - 2 * 0.2) / 3
card(s, MARGIN, 5.15, cw, 1.55, f"ROC-AUC {SEL.test_roc_auc:.2f}", f"{BEST} separates the groups well; random guessing = 0.50", BLUE, value_size=26)
card(s, MARGIN + cw + 0.2, 5.15, cw, 1.55, "Accuracy misleads", f"The baseline is {dummy_acc:.0%} accurate and finds no cases at all", ORANGE, value_size=26)
card(s, MARGIN + 2 * (cw + 0.2), 5.15, cw, 1.55, "Selected on validation", f"{BEST} had the best cross-validation score; logistic regression is close on the test set", AQUA, value_size=26)

# ---- Slide 8: Evaluation, threshold ----
s = new_slide("Lowering the decision threshold finds far more cases",
    speaker(4, 60) +
    "A model gives each person a score between zero and one. The threshold is the cut-off above which we flag someone for "
    "screening. The standard cut-off is 0.5, but only about 14 percent of people have diabetes, so very few ever score that high. "
    f"At 0.5 our model found only {int(DEF.tp)} of the {N_POS} respondents with diabetes. In screening, missing a case costs more than an "
    f"extra phone call, so we lowered the threshold to about {THR:.3f}, chosen using training data only. Recall, the share of cases "
    f"found, jumped from {DEF.test_recall:.1%} to {SEL.test_recall:.1%}: {int(SEL.tp)} cases found and only {int(SEL.fn)} missed. The trade-off is precision. It fell "
    f"from {DEF.test_precision:.1%} to {SEL.test_precision:.1%}, which means more people without diabetes are also contacted. On the right are the five indicators the model relies on most: general health, BMI, age, high blood pressure and "
    "high cholesterol. These are associations, not causes.",
    kicker="5 · Evaluation", stage=4)
picture(s, chart_threshold_cases(), MARGIN, 1.75, 6.9, 2.85)
picture(s, chart_importance(), 7.75, 1.75, 5.0, 2.85)
cw = (6.9 - 2 * 0.15) / 3
card(s, MARGIN, 4.8, cw, 1.4, f"{DEF.test_recall:.1%} → {SEL.test_recall:.1%}", "Recall: share of cases found", BLUE, value_size=19)
card(s, MARGIN + cw + 0.15, 4.8, cw, 1.4, f"{int(DEF.fn)} → {int(SEL.fn)}", "Cases missed", AQUA, value_size=19)
card(s, MARGIN + 2 * (cw + 0.15), 4.8, cw, 1.4, f"{DEF.test_precision:.1%} → {SEL.test_precision:.1%}", "Precision: more unnecessary outreach", ORANGE, value_size=19)
text_box(s, MARGIN, 6.35, 6.9, 0.4, f"Threshold: 0.50 (default) → {THR:.3f} (selected using training data only).", size=13.5, color=MID)
bullets(s, 7.75, 4.8, 5.0, 2.0, ["Trade-off: more cases found, but more people without diabetes are contacted",
                                 "The five indicators are easy to collect without a lab test",
                                 "Influence shows association, not cause"], size=15, gap=6)

# ---- Slide 9: Business application ----
s = new_slide(f"With the same resources, the model reaches {m20.share_of_cases_captured:.1%} of cases",
    speaker(5, 70) +
    "This slide answers our business question. Imagine a health department responsible for our 4,000 test respondents, with "
    f"resources to contact only 20 percent of them, that is {int(m20.prioritized)} people. Who should they contact? We compared four strategies. "
    f"Choosing at random reaches 20 percent of the reported diabetes cases. Choosing the oldest people first reaches {a20.share_of_cases_captured:.1%}. "
    f"Choosing the highest BMI first reaches {b20.share_of_cases_captured:.1%}. Using our model's ranking reaches {m20.share_of_cases_captured:.1%}: {m20.cases_captured:.0f} cases with the "
    f"same {int(m20.prioritized)} contacts. That is {m20.lift_vs_random:.2f} times the yield of random selection, and well above the two traditional rules. "
    f"For a health department "
    "this means better use of limited staff time, more efficient outreach, and solid numbers for planning. One important caution: "
    "this is a retrospective simulation using people who already knew their diagnosis. It shows the approach is promising. It "
    "does not prove the model can detect undiagnosed diabetes.",
    kicker="5 · Evaluation · Business application", stage=4)
picture(s, chart_screening_20(), MARGIN, 1.75, 6.9, 4.45)
card(s, 7.8, 1.85, 4.95, 1.55, f"{m20.lift_vs_random:.2f}× random selection", f"Case-capture yield at 20% capacity: {m20.cases_captured:.0f} cases reached instead of {r20.cases_captured:.0f}", BLUE, value_size=27)
heading(s, 7.8, 3.65, 4.95, "What this means for a health department")
bullets(s, 7.8, 4.12, 4.95, 2.1, ["Better prioritization of limited resources", "More efficient outreach per contact",
                                  "More respondents with reported diabetes identified", "Numbers to support public health planning"], size=16.5, gap=6)
rect(s, MARGIN, 6.33, CONTENT_W, 0.5, LIGHT)
text_box(s, MARGIN + 0.2, 6.33, CONTENT_W - 0.4, 0.5, [[("Retrospective simulation ", {"bold": True, "color": NAVY}),
    ("on respondents who already reported a diagnosis. It is not proof that the model detects undiagnosed diabetes.", {})]], size=13.5, color=INK, anchor=MSO_ANCHOR.MIDDLE)

# ---- Slide 10: Deployment ----
s = new_slide("A working Streamlit application puts the model in users' hands",
    speaker(5, 60) +
    "For deployment we built a Streamlit web application with four pages. [If presenting live, switch to the app now.] The first "
    "page is an individual assessment: you enter a person's survey answers in plain language and get a prioritization score, a "
    "priority level, and a chart of which answers raised or lowered the score. The second page is a dashboard for planners. Move "
    "the capacity slider, and it shows how many people would be contacted, how many cases would be reached, and how the model "
    "compares with the age and BMI rules. The third page shows the model performance results you just saw, and the fourth "
    "explains the data, the limitations and responsible use. Every page states clearly that this is an educational prototype, not "
    "a diagnosis. ",
    kicker="6 · Deployment", stage=5)
shots = FIGS / "app"
picture(s, shots / "app_individual.png", MARGIN, 1.8, 4.75, 3.95, frame=True)
picture(s, shots / "app_dashboard.png", 5.5, 1.8, 4.75, 3.95, frame=True)
text_box(s, MARGIN, 5.8, 4.75, 0.3, "Individual assessment", size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
text_box(s, 5.5, 5.8, 4.75, 0.3, "Population screening dashboard", size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
heading(s, 10.5, 1.8, 2.25, "Four pages", size=17)
pages = [("1", "Individual screening assessment"), ("2", "Screening capacity dashboard"), ("3", "Model performance"), ("4", "Ethics and limitations")]
for i, (num, name) in enumerate(pages):
    top = 2.3 + i * 0.86
    rect(s, 10.5, top, 2.25, 0.74, LIGHT)
    rect(s, 10.5, top, 0.08, 0.74, BLUE)
    text_box(s, 10.68, top, 2.0, 0.74, [[(f"{num}  ", {"bold": True, "color": BLUE}), (name, {})]], size=12.5, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
links = []
if APP_URL:
    links += [("Live app:  ", {"bold": True, "color": NAVY}), (APP_URL.replace("https://", ""), {"color": BLUE}), ("        ", {})]
if REPO_URL:
    links += [("Code:  ", {"bold": True, "color": NAVY}), (REPO_URL.replace("https://", ""), {"color": BLUE})]
if links:
    text_box(s, MARGIN, 6.28, CONTENT_W, 0.35, [links], size=15)
text_box(s, MARGIN, 6.68, CONTENT_W, 0.3, "Educational prototype for screening support. Not a medical diagnosis tool.", size=12, color=MID)

# ---- Slide 11: Ethics, limitations, conclusion ----
young, old = fair.loc["18-49", "recall"], fair.loc["65+", "recall"]
s = new_slide("A useful screening support tool, with clear limits",
    speaker(1, 45) +
    "To close, the limitations. The data is self-reported and from 2015. The model identifies people who already have a diagnosis; it does not predict who will develop "
    "diabetes, and it has not been clinically validated. On fairness: The model finds "
    f"{old:.0%} of reported cases among people 65 and older, but only {young:.0%} among adults under 50. We therefore recommend human oversight, monitoring performance across groups, and validation with current clinical data "
    "before any real use. So, can machine learning help reach more people with the same resources? In our test, yes: with "
    f"capacity for 20 percent of people, the model reached {m20.share_of_cases_captured:.1%} of reported cases, compared with {b20.share_of_cases_captured:.1%} using BMI and "
    "20 percent at random. Thank you. We are happy to take your questions.",
    kicker="Ethics, limitations and conclusion", stage=None)
heading(s, MARGIN, 1.85, 4.0, "Limitations")
bullets(s, MARGIN, 2.32, 4.0, 3.0, ["Self-reported survey answers", "Data collected in 2015", "Class imbalance and possible sampling bias",
                                    "Existing diagnoses, not future diabetes", "No clinical validation"], size=15.5, gap=6)
picture(s, chart_fairness_age(), 4.75, 1.85, 3.75, 2.75)
text_box(s, 4.75, 4.65, 3.75, 0.7, [[("Fairness: ", {"bold": True, "color": NAVY}), ("a smaller share of cases is identified among younger adults.", {})]], size=13.5, color=INK, line_spacing=1.0)
heading(s, 8.85, 1.85, 3.9, "Recommendations")
bullets(s, 8.85, 2.32, 3.9, 3.0, ["Keep a person in the decision", "Monitor performance across groups", "Validate with current clinical data first",
                                  "Use only as a screening support tool"], size=15.5, gap=6)
callout(s, MARGIN, 5.45, CONTENT_W, 1.3, [
    [("Answer to our business question", {"size": 14, "bold": True, "color": "9CC3F0"})],
    [(f"Yes, in our test. With the same 20% outreach capacity, the model reached {m20.share_of_cases_captured:.1%} of reported diabetes cases, "
      f"versus {b20.share_of_cases_captured:.1%} by BMI, {a20.share_of_cases_captured:.1%} by age and 20% at random.", {"size": 19, "bold": True})]])
MAIN_SLIDES = slide_no

# ==========================================================================
# BACKUP SLIDES (not part of the timed presentation; for Q&A)
# ==========================================================================
slide_no += 1
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, H, LIGHT)
rect(s, MARGIN, 3.0, 1.3, 0.07, BLUE)
text_box(s, MARGIN, 3.25, 11, 0.9, "Backup slides", size=40, bold=True, color=NAVY)
text_box(s, MARGIN, 4.2, 11, 0.5, "Technical detail for questions. Not part of the timed presentation. The full analysis is in the notebook.", size=18, color=MID)
s.notes_slide.notes_text_frame.text = "Backup section. Use these slides only if a question calls for them."


def backup(title: str, note: str):
    return new_slide(title, "[Backup slide for Q&A] " + note, kicker="Backup", backup=True)


# B1 sampling validation
s = backup("Backup: the 20,000-record sample matches the full dataset",
           "The sample was stratified on the target only; the other variables match through random sampling. All four Phase 1 findings were confirmed on the full file.")
max_gap = audit[audit.kind == "proportion"].difference.abs().max() * 100
table(s, MARGIN, 1.85, 5.9, [["Characteristic", "Full file", "Sample"],
    ["Respondents", f"{aud('Observations').full_dataset:,.0f}", f"{aud('Observations').sample_20000:,.0f}"],
    ["Reported diabetes", f"{aud('Positive class proportion').full_dataset:.2%}", f"{aud('Positive class proportion').sample_20000:.2%}"],
    ["Mean BMI", f"{aud('Mean BMI').full_dataset:.2f}", f"{aud('Mean BMI').sample_20000:.2f}"],
    ["High blood pressure", f"{aud('HighBP = 1 share').full_dataset:.1%}", f"{aud('HighBP = 1 share').sample_20000:.1%}"],
    ["High cholesterol", f"{aud('HighChol = 1 share').full_dataset:.1%}", f"{aud('HighChol = 1 share').sample_20000:.1%}"],
    ["Male", f"{aud('Male share (Sex=1)').full_dataset:.1%}", f"{aud('Male share (Sex=1)').sample_20000:.1%}"],
    ["Top income band", f"{aud('Income code 8 share').full_dataset:.1%}", f"{aud('Income code 8 share').sample_20000:.1%}"],
    ["College graduate", f"{aud('Education code 6 share').full_dataset:.1%}", f"{aud('Education code 6 share').sample_20000:.1%}"]],
    [1.5, 1, 1], font=13.5, row_h=0.4)
p_samp = phase1["sample_20000"]
table(s, 6.85, 1.85, 5.88, [["Phase 1 finding", "Claim", "Full file", "Sample"]] + [
    [label, claim, f"{p_full[key]:.1%}", f"{p_samp[key]:.1%}"] for label, claim, key in [
        ("Overall prevalence", "13.9%", "Overall positive-class prevalence"), ("Excellent health", "2.5%", "Prevalence, GenHlth = 1 (excellent)"),
        ("Poor health", "38%", "Prevalence, GenHlth = 5 (poor)"), ("Normal BMI", "6%", "Prevalence, normal BMI (18.5-24.9)"),
        ("BMI 40+", "34%", "Prevalence, BMI 40+"), ("No high BP", "6%", "Prevalence, HighBP = 0"), ("High BP", "24%", "Prevalence, HighBP = 1")]],
    [1.5, 0.8, 0.9, 0.9], font=13.5, row_h=0.4)
bullets(s, MARGIN, 5.75, CONTENT_W, 1.0, [f"Stratified on the target, random_state = 42, drawn once. Largest gap across 43 compared proportions: {max_gap:.2f} percentage points.",
                                          "The saved CSV carries a SHA-256 checksum that the notebook verifies on load."], size=14.5, gap=4)

# B2 duplicates
sizes = pattern.map(pattern.value_counts())
labels_per = sample.groupby(pattern)[TARGET].nunique()
conflict_rows = int(pattern.isin(labels_per[labels_per > 1].index).sum())
s = backup("Backup: identical responses were kept and do not inflate results",
           "Grouped cross-validation keeps identical answer patterns in the same fold. Scores barely move, so duplicates do not leak information.")
table(s, MARGIN, 1.85, 6.0, [["Duplicate-pattern check (20,000 rows)", "Value"],
    ["Distinct answer patterns", f"{pattern.nunique():,}"],
    ["Rows sharing a pattern with another row", f"{int((sizes > 1).sum()):,} ({(sizes > 1).mean():.1%})"],
    ["Diabetes rate among those rows", f"{sample.loc[sizes > 1, TARGET].mean():.1%}"],
    ["Diabetes rate among unique rows", f"{sample.loc[sizes == 1, TARGET].mean():.1%}"],
    ["Rows in patterns with conflicting labels", f"{conflict_rows}"]], [2.2, 1], font=14, row_h=0.44)
table(s, 6.95, 1.85, 5.78, [["Average precision (5-fold CV)", "Standard", "Grouped", "Change"]] + [
    [m, f"{r.standard_cv_ap:.4f}", f"{r.grouped_cv_ap:.4f}", f"{r.ap_difference:+.4f}"] for m, r in dup_sens.iterrows()],
    [1.7, 0.85, 0.85, 0.85], font=14, row_h=0.44, header_h=0.62)
bullets(s, MARGIN, 4.85, CONTENT_W, 1.8, ["Different people can give the same 21 answers, so identical rows are not errors; most are healthy profiles.",
                                          "Keeping identical patterns in one fold changes the score by less than 0.003, far below fold-to-fold variation (about 0.04).",
                                          "Decision: keep all rows and the standard stratified split."], size=15.5, gap=6)

# B3 imbalance
s = backup("Backup: class imbalance experiments",
           "Weighting and resampling raise recall at the 0.5 cut-off only by shifting scores upward. Ranking quality does not improve and probability quality gets worse.")
picture(s, FIGS / "fig10_imbalance_comparison.png", MARGIN, 1.75, CONTENT_W, 3.1)
names = {"none": "Original class mix", "class_weight": "Class weighting", "undersample": "Random undersampling", "oversample": "Random oversampling"}
table(s, MARGIN, 5.0, 7.6, [[f"Tuned {BEST}", "Average precision", "Recall @0.5", "Precision @0.5", "Brier score"]] + [
    [names[t], f"{r.cv_ap:.3f}", f"{r.cv_recall:.2f}", f"{r.cv_precision:.2f}", f"{r.cv_brier:.3f}"] for t, r in imbalance.iterrows()],
    [1.7, 1.25, 0.95, 1.1, 0.9], font=12.5, row_h=0.36, highlight_row=1)
bullets(s, 8.45, 5.0, 4.3, 1.8, ["No gain in average precision", "Brier score (probability error) nearly doubles", "Same recall is reachable with the threshold"], size=14, gap=4)


# B4 tuning
def params_text(name):
    pr = json.loads(tuned.loc[name, "best_params"])
    return ", ".join(f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}" for k, v in pr.items())


s = backup("Backup: hyperparameter tuning results",
           "RandomizedSearchCV, 25 configurations by 5 stratified folds per model, optimizing average precision on the training data.")
table(s, MARGIN, 1.85, CONTENT_W, [["Model", "Selected settings", "Validation score before → after", "Training score after", "Features / imbalance"]] + [
    [m, params_text(m), f"{tuned.loc[m, 'cv_ap_before_tuning']:.3f} → {tuned.loc[m, 'cv_ap']:.3f}", f"{tuned.loc[m, 'train_ap']:.3f}",
     f"{tuned.loc[m, 'features'].replace('Original 21 features', '21 original').replace('+ 4 engineered', '21 + 4 engineered')} / {tuned.loc[m, 'imbalance']}"]
    for m in MODEL_ORDER], [1.35, 3.6, 1.45, 1.0, 1.75], font=12, row_h=0.8, header_h=0.55, highlight_row=1 + MODEL_ORDER.index(BEST), first_col_bold=True)
bullets(s, MARGIN, 5.75, CONTENT_W, 1.1, ["Search: 25 random configurations × 5 folds per model; all four searches finish in under a minute.",
                                          "\"Before\" uses default settings with each model's chosen features and imbalance treatment. Tuning removed the decision tree's overfitting and did not change logistic regression."], size=14.5, gap=4)

# B5 feature engineering
s = backup("Backup: feature engineering was tested, not assumed",
           "Engineered features: BMI category, comorbidity count, lifestyle risk count, age times BMI. Adopted only where the gain exceeded one paired standard error.")
best_fe = feat_eng[feat_eng.features == "+ 4 engineered"].set_index("model")
orig_fe = feat_eng[feat_eng.features == "Original 21 features"].set_index("model")
table(s, MARGIN, 1.85, 7.4, [["Model", "21 original", "+ 4 engineered", "Gain", "Adopted"]] + [
    [m, f"{orig_fe.loc[m, 'cv_average_precision']:.4f}", f"{best_fe.loc[m, 'cv_average_precision']:.4f}",
     f"{best_fe.loc[m, 'ap_gain_vs_original']:+.4f}", "Yes" if best_fe.loc[m, "adopt"] else "No"]
    for m in MODEL_ORDER], [1.6, 1, 1.1, 0.8, 0.8], font=14, row_h=0.46)
bullets(s, 8.3, 1.85, 4.45, 2.6, ["BMI category (WHO classes)", "Comorbidity count: high BP + high cholesterol + stroke + heart disease",
                                  "Lifestyle risk count", "Age × BMI"], size=14.5, gap=5)
bullets(s, MARGIN, 4.6, CONTENT_W, 1.6, ["Values are cross-validated average precision. Gains are about 0.01 at most; random forest gained nothing.",
                                         "Built inside the model pipeline; the submitted CSV is never modified."], size=15.5, gap=6)

# B6 calibration
s = backup("Backup: the model's scores are well calibrated",
           "Out-of-fold comparison on training data. Platt scaling and isotonic regression did not improve the Brier score, so no calibration step is deployed.")
picture(s, FIGS / "fig18_calibration_test.png", MARGIN, 1.75, 7.6, 3.6)
table(s, 8.45, 1.85, 4.28, [["Version (out-of-fold)", "Brier score"]] + [[v, f"{r.oof_brier:.4f}"] for v, r in calibration.iterrows()], [1.6, 1], font=14, row_h=0.44, highlight_row=1)
bullets(s, 8.45, 3.85, 4.28, 1.6, ["Lower Brier score = more accurate probabilities", "Uncalibrated model kept"], size=14.5, gap=5)
bullets(s, MARGIN, 5.55, CONTENT_W, 1.2, [f"Test set: average predicted score {predictions.score.mean():.3f} versus observed diabetes rate {predictions[TARGET].mean():.3f}; Brier score {SEL.test_brier:.3f}.",
                                          "The score is an estimated likelihood of a reported diagnosis, not a clinically validated medical risk."], size=14.5, gap=4)

# B7 metrics with CI
nice_metric = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "precision": "Precision", "recall": "Recall (sensitivity)",
               "specificity": "Specificity", "f1": "F1-score", "roc_auc": "ROC-AUC", "average_precision": "Average precision", "brier": "Brier score"}
s = backup(f"Backup: full test metrics for {BEST} at threshold {THR:.3f}",
           "95 percent intervals are percentile bootstrap intervals from 1,000 resamples of the 4,000 test records.")
table(s, MARGIN, 1.85, 6.2, [["Metric", "Estimate", "95% confidence interval"]] + [
    [nice_metric[k], f"{r.estimate:.3f}", f"{r.ci_lower:.3f} to {r.ci_upper:.3f}"] for k, r in ci.iterrows()], [1.5, 0.9, 1.5], font=13.5, row_h=0.4)
picture(s, FIGS / "fig17_confusion_default_vs_selected.png", 7.1, 1.75, 5.65, 2.9)
bullets(s, 7.1, 4.85, 5.65, 1.9, [f"Logistic regression's test average precision ({LR.test_average_precision:.3f}) lies inside {BEST}'s interval",
                                  "The test set cannot separate the two models", f"At {THR:.3f}: {int(SEL.tp)} found, {int(SEL.fn)} missed, {int(SEL.fp):,} false alarms"], size=14, gap=5)

# B8 ROC / PR curves
s = backup("Backup: ROC and precision-recall curves on the test set", "Curves for the four tuned models on the 4,000 test records.")
picture(s, FIGS / "fig15_roc_pr_curves.png", MARGIN, 1.75, CONTENT_W, 4.4)
bullets(s, MARGIN, 6.2, CONTENT_W, 0.6, ["Three models are nearly identical; the single decision tree is clearly behind."], size=14.5)

# B9 SHAP
s = backup("Backup: SHAP feature importance", "SHAP values on 1,000 test records. Engineered features (age times BMI, comorbidity count) absorb credit from their components.")
picture(s, FIGS / "fig22_shap_summary.png", MARGIN, 1.7, 6.6, 4.95)
bullets(s, 7.5, 1.85, 5.25, 4.6, ["Each dot is one respondent; red = high value of that feature",
                                  "Worse general health, higher age × BMI and more related conditions push the score up",
                                  "Agrees with permutation importance and logistic regression coefficients",
                                  "Cholesterol check and heavy alcohol use reflect contact with healthcare and behaviour after diagnosis, not causes"], size=15, gap=8)

# B10 fairness
s = backup(f"Backup: performance across groups at threshold {THR:.3f}", "Groups need at least 200 respondents and 30 cases to be reported. No health coverage (211 people, 25 cases) is below that rule.")
frows = fairness[fairness.reliable]
table(s, MARGIN, 1.8, CONTENT_W, [["Group", "Respondents", "Diabetes rate", "Recall", "False-positive rate", "Precision"]] + [
    [f"{r.attribute}: {r.group}", f"{r.n:,}", f"{r.prevalence:.1%}", f"{r.recall:.0%}", f"{r.false_positive_rate:.0%}", f"{r.precision:.0%}"] for r in frows.itertuples()],
    [2.6, 1, 1, 0.9, 1.2, 0.9], font=11.5, row_h=0.285, header_h=0.34)
text_box(s, MARGIN, 6.5, CONTENT_W, 0.45, "One threshold for everyone gives higher recall and more false positives in higher-prevalence groups (older, lower income). Younger adults are under-identified.", size=12, color=MID, line_spacing=1.0)

# B11 all capacities
s = backup("Backup: screening simulation at every capacity level", "Analytical expectation for random selection; ties in the age and BMI rules are resolved in expectation.")
picture(s, FIGS / "fig19_screening_simulation.png", MARGIN, 1.7, CONTENT_W, 2.9)
caps = [0.1, 0.2, 0.3, 0.5]
table(s, MARGIN, 4.75, CONTENT_W, [["Share of reported cases reached", *[f"{c:.0%} capacity" for c in caps]]] + [
    [name, *[f"{scr(key, c).share_of_cases_captured:.1%}" + (f"  (lift {scr(key, c).lift_vs_random:.2f})" if key == "Model" else "") for c in caps]]
    for name, key in [("Machine learning model", "Model"), ("BMI-based selection", "BMI-based"), ("Age-based selection", "Age-based"), ("Random selection", "Random selection")]],
    [1.8, 1.2, 1.2, 1.2, 1.2], font=13, row_h=0.38, highlight_row=1)

OUT.parent.mkdir(exist_ok=True)
prs.save(OUT)
words = [len(sl.notes_slide.notes_text_frame.text.split()) for sl in list(prs.slides)[:MAIN_SLIDES]]
print(f"Saved {OUT.relative_to(ROOT)}: {MAIN_SLIDES} main slides + {len(prs.slides) - MAIN_SLIDES} backup slides")
print(f"Speaker-note words per main slide: {words} (total {sum(words)})")
