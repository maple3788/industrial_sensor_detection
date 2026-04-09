from typing import Tuple

import pandas as pd

from src.config import MIN_POINTS_PER_UNIT, SENSOR_COLS


def drop_constant_sensors(df: pd.DataFrame, threshold: float = 1e-8) -> Tuple[pd.DataFrame, list[str]]:
    """
    Remove sensor columns with almost no variance.
    """
    variances = df[SENSOR_COLS].var()
    active_sensors = variances[variances > threshold].index.tolist()
    keep_cols = [c for c in df.columns if c not in SENSOR_COLS] + active_sensors
    return df[keep_cols].copy(), active_sensors


def filter_short_units(df: pd.DataFrame, min_points: int = MIN_POINTS_PER_UNIT) -> pd.DataFrame:
    """
    Remove units with very short trajectories.
    """
    sizes = df.groupby("unit_id").size()
    valid_units = sizes[sizes >= min_points].index
    return df[df["unit_id"].isin(valid_units)].copy()


def add_degradation_proxy_label(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Proxy anomaly label:
    1 if RUL <= horizon, else 0.

    This is NOT a true anomaly label from maintenance logs.
    It is a practical proxy to evaluate early degradation detection.
    """
    out = df.copy()
    out["is_degrading"] = (out["rul"] <= horizon).astype(int)
    return out
