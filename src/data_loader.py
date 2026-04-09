from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config import RUL_FILE, SENSOR_COLS, SETTING_COLS, TEST_FILE, TRAIN_FILE


def _cmapss_columns() -> list[str]:
    return ["unit_id", "cycle"] + SETTING_COLS + SENSOR_COLS


def load_cmapss_split(file_path: Path) -> pd.DataFrame:
    """
    Load a CMAPSS split file (train/test FD00X format).
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {file_path}. "
            "Run scripts/download_cmapss.py first."
        )

    df = pd.read_csv(file_path, sep=r"\s+", header=None)
    # Some files have trailing empty columns due to spacing.
    df = df.dropna(axis=1, how="all")
    df.columns = _cmapss_columns()
    return df


def add_train_rul(df_train: pd.DataFrame) -> pd.DataFrame:
    """
    For CMAPSS train, failure happens at last cycle in each unit.
    RUL = max_cycle(unit) - cycle.
    """
    max_cycle = df_train.groupby("unit_id")["cycle"].transform("max")
    out = df_train.copy()
    out["rul"] = max_cycle - out["cycle"]
    return out


def add_test_rul(df_test: pd.DataFrame, rul_file: Path = RUL_FILE) -> pd.DataFrame:
    """
    For CMAPSS test, provided RUL is the remaining life after final observed cycle.
    Convert to per-time-step RUL for each test unit.
    """
    if not rul_file.exists():
        raise FileNotFoundError(
            f"Missing RUL file: {rul_file}. Run scripts/download_cmapss.py first."
        )

    rul_end = pd.read_csv(rul_file, sep=r"\s+", header=None).dropna(axis=1, how="all")
    rul_end.columns = ["rul_end"]
    rul_end["unit_id"] = range(1, len(rul_end) + 1)

    max_cycle = df_test.groupby("unit_id")["cycle"].transform("max")
    out = df_test.copy()
    out = out.merge(rul_end, on="unit_id", how="left")
    out["rul"] = out["rul_end"] + (max_cycle - out["cycle"])
    out = out.drop(columns=["rul_end"])
    return out


def load_cmapss_fd001() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load train/test FD001 with derived RUL.
    """
    train = load_cmapss_split(TRAIN_FILE)
    test = load_cmapss_split(TEST_FILE)
    train = add_train_rul(train)
    test = add_test_rul(test)
    return train, test
