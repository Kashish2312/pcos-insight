"""Tests for Excel dataset loading, data cleaning, type auditing, and leakage prevention."""

import pandas as pd

import config
from src.data_cleaning import normalize_column_name, run_data_cleaning
from src.data_loader import load_cleaned_dataset, load_instructions_sheet, load_raw_dataset


def test_raw_excel_and_instructions_load():
    raw_df = load_raw_dataset()
    instructions = load_instructions_sheet()
    assert len(raw_df) == 541
    assert len(instructions) > 0
    assert config.TARGET_COL in raw_df.columns


def test_column_normalization():
    assert normalize_column_name("  Height(Cm) ") == "Height(Cm)"
    assert normalize_column_name("  I   beta-HCG(mIU/mL)") == "I beta-HCG(mIU/mL)"


def test_cleaning_outputs_and_reports():
    res = run_data_cleaning(save_outputs=False)
    df = res["df_cleaned"]
    assert df.shape == (541, 44)
    assert all(not c.startswith("Unnamed:") for c in df.columns)
    assert res["summary"]["validation_passed"] is True
    assert res["duplicate_report"]["exact_duplicate_rows"] == 0
    assert set(df[config.TARGET_COL].unique()) == {0, 1}
    # Row 123 had '1.99.' -> unambiguously fixed to 1.99
    assert float(df.loc[123, "II beta-HCG(mIU/mL)"]) == 1.99
    # Row 305 had 'a' in AMH -> coerced to NaN (imputed inside CV folds, never globally)
    assert pd.isna(df.loc[305, "AMH(ng/mL)"])


def test_saved_processed_files_exist():
    assert config.CLEANED_CSV_PATH.is_file()
    assert config.CLEANED_EXCEL_PATH.is_file()
    assert config.DATA_TYPE_REPORT_PATH.is_file()
    assert config.DUPLICATE_REPORT_PATH.is_file()
    assert config.TARGET_REPORT_PATH.is_file()
    df, msg = load_cleaned_dataset()
    assert df is not None and len(df) == 541
