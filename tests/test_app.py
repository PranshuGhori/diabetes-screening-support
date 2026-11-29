"""The Streamlit app runs every page with the saved model and reports the notebook's numbers."""
import json

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT

PAGES = ["Individual screening assessment", "Population screening dashboard", "Model performance", "About and limitations"]


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_error(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception


def test_individual_assessment_returns_a_score(app):
    app.sidebar.radio[0].set_value(PAGES[0]).run()
    app.button[0].click().run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Prioritization score" in labels
    score = float(app.metric[labels.index("Prioritization score")].value.rstrip("%")) / 100
    assert 0 <= score <= 1


def test_dashboard_matches_notebook_at_20_percent(app):
    app.sidebar.radio[0].set_value(PAGES[1]).run()
    values = {m.label: m.value for m in app.metric}
    assert values["Respondents prioritised"] == "800"
    assert values["Reported cases captured"] == "309"


def test_performance_page_shows_saved_metrics(app):
    meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())
    app.sidebar.radio[0].set_value(PAGES[2]).run()
    values = {m.label: m.value for m in app.metric}
    assert values["Recall"] == f"{meta['test_metrics_at_threshold']['recall']:.3f}"
    assert values["Average precision"] == f"{meta['test_metrics_at_threshold']['average_precision']:.3f}"
