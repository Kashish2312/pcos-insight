"""Dataset loading helpers for raw Excel workbook and cleaned processed outputs."""

from pathlib import Path
from typing import List, Optional, Tuple

import openpyxl
import pandas as pd

import config


def dataset_exists(raw_path: Path = config.RAW_DATASET_PATH) -> bool:
    """Return True if the raw Excel workbook exists on disk."""
    return Path(raw_path).is_file()


def get_missing_dataset_message(raw_path: Path = config.RAW_DATASET_PATH) -> str:
    """Return clear instructions when the raw Excel workbook is missing."""
    return (
        f"Raw dataset not found at `{raw_path}`.\n\n"
        f"Please place `{config.RAW_DATASET_FILENAME}` inside `data/raw/`, "
        f"then run `python -m src.train_all` to clean the data and train all models."
    )


def load_instructions_sheet(raw_path: Path = config.RAW_DATASET_PATH) -> List[str]:
    """Read non-empty lines from the Instructions worksheet for auditability."""
    path = Path(raw_path)
    if not path.is_file():
        raise FileNotFoundError(get_missing_dataset_message(path))

    wb = openpyxl.load_workbook(path, data_only=True)
    if config.INSTRUCTIONS_SHEET_NAME not in wb.sheetnames:
        return []

    ws = wb[config.INSTRUCTIONS_SHEET_NAME]
    lines: List[str] = []
    for row in ws.iter_rows(values_only=True):
        parts = [str(cell).strip() for cell in row if cell is not None and str(cell).strip() != ""]
        if parts:
            lines.append(" — ".join(parts))
    return lines


def load_raw_dataset(raw_path: Path = config.RAW_DATASET_PATH) -> pd.DataFrame:
    """Load the primary Full_new worksheet from the original Excel workbook without modifying it."""
    path = Path(raw_path)
    if not path.is_file():
        raise FileNotFoundError(get_missing_dataset_message(path))

    xl = pd.ExcelFile(path, engine="openpyxl")
    if config.PRIMARY_SHEET_NAME not in xl.sheet_names:
        raise ValueError(
            f"Expected worksheet '{config.PRIMARY_SHEET_NAME}' not found. "
            f"Available sheets: {xl.sheet_names}"
        )
    return pd.read_excel(path, sheet_name=config.PRIMARY_SHEET_NAME, engine="openpyxl")


def load_cleaned_dataset(
    cleaned_csv_path: Path = config.CLEANED_CSV_PATH,
    cleaned_excel_path: Path = config.CLEANED_EXCEL_PATH,
) -> Tuple[Optional[pd.DataFrame], str]:
    """Load the cleaned processed dataset (CSV preferred for fast typed loading, Excel fallback)."""
    csv_path = Path(cleaned_csv_path)
    xlsx_path = Path(cleaned_excel_path)

    if csv_path.is_file():
        df = pd.read_csv(csv_path)
        return df, "Loaded cleaned CSV dataset successfully."
    if xlsx_path.is_file():
        df = pd.read_excel(xlsx_path, engine="openpyxl")
        return df, "Loaded cleaned Excel dataset successfully."
    return None, "Cleaned dataset not found. Run `python -m src.data_cleaning` or `python -m src.train_all`."
