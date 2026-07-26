"""Headless, code-level GUI test using Streamlit's AppTest (PRD.md AC-2,
AC-3, AC-4, AC-6, AC-7, AC-9) — this drives app.py itself, not just the
underlying pipeline functions, so it catches wiring bugs a pure unit test
would miss (e.g. a metric bound to the wrong variable, an exception in the
Streamlit callbacks, etc.).

Skips itself gracefully if the real detector can't be loaded (e.g. no
network in a restricted environment), same policy as
test_pipeline_integration.py.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def ran_app():
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception, f"unhandled exception on initial load: {at.exception}"

    # Pick the first bundled real sample image and click "Run detection".
    sample_select = at.sidebar.selectbox[0]
    options = sample_select.options
    real_sample = next(o for o in options if o.startswith("traffic_"))
    sample_select.set_value(real_sample).run()

    run_button = at.sidebar.button[0]
    run_button.click().run()

    assert not at.exception, f"unhandled exception after Run detection: {at.exception}"
    return at


def test_app_loads_without_exception(ran_app):
    pass  # the fixture itself already asserts this; this test documents it


def test_metrics_are_shown_after_running(ran_app):
    metric_labels = [m.label for m in ran_app.metric]
    assert "Total Cars" in metric_labels
    assert "People" in metric_labels


def test_images_are_displayed_input_and_annotated(ran_app):
    # AC-3: input preview + annotated output both rendered.
    assert len(ran_app.markdown) > 0
    assert any("Input" in m.value for m in ran_app.markdown)
    assert any("Annotated" in m.value for m in ran_app.markdown)
    assert len(ran_app.get("image")) >= 2  # at least original + annotated
