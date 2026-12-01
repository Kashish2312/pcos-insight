"""Streamlit AppTest smoke tests across all 8 pages of PCOS INSIGHT."""

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent

PAGE_FILES = [
    "app.py",
    "pages/1_Dataset_Explorer.py",
    "pages/2_Data_Analysis.py",
    "pages/3_Model_Comparison.py",
    "pages/4_Risk_Screening.py",
    "pages/5_Symptom_Analysis.py",
    "pages/6_Explainable_AI.py",
    "pages/7_About.py",
]


@pytest.mark.parametrize("rel_path", PAGE_FILES)
def test_page_renders_without_exception(rel_path: str):
    at = AppTest.from_file(str(ROOT / rel_path), default_timeout=30)
    at.run()
    assert not at.exception, f"{rel_path} raised exception: {at.exception}"


def test_risk_screening_form_submission():
    at = AppTest.from_file(str(ROOT / "pages/4_Risk_Screening.py"), default_timeout=45)
    at.run()
    assert not at.exception
    # Submit the form with valid defaults
    submit_btns = [b for b in at.button if "Run Screening Prediction" in (b.label or "")]
    assert len(submit_btns) == 1
    submit_btns[0].click().run()
    assert not at.exception
