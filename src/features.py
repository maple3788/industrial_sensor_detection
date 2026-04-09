from typing import Iterable

import numpy as np
import pandas as pd

from src.config import ROLLING_WINDOWS, SLOPE_WINDOW


def _rolling_slope(values: pd.Series) -> float:
    """
    Slope of y over index x in a rolling window.
    """
    if values.isna().any():
        return np.nan
    x = np.arange(len(values))
    y = values.to_numpy()
    x_mean = x.mean()
    y_mean = y.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0
    return float(((x - x_mean) * (y - y_mean)).sum() / denom)


def add_unitwise_normalized_sensors(df: pd.DataFrame, sensor_cols: Iterable[str]) -> pd.DataFrame:
    """
    Add per-unit z-score columns to reduce inter-unit baseline differences.
    """
    out = df.copy()
    for col in sensor_cols:
        # Robust z-score per unit; avoids scipy warnings for near-constant series.
        out[f"{col}_z"] = out.groupby("unit_id")[col].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
        ).fillna(0.0)
    return out


def add_rolling_features(df: pd.DataFrame, sensor_cols: Iterable[str]) -> pd.DataFrame:
    """
    Rolling mean/std/slope by unit and cycle order.
    """
    out = df.sort_values(["unit_id", "cycle"]).copy()
    group = out.groupby("unit_id", group_keys=False)
    new_cols: dict[str, pd.Series] = {}

    for col in sensor_cols:
        for w in ROLLING_WINDOWS:
            new_cols[f"{col}_roll_mean_{w}"] = group[col].transform(
                lambda s: s.rolling(window=w, min_periods=1).mean()
            )
            new_cols[f"{col}_roll_std_{w}"] = group[col].transform(
                lambda s: s.rolling(window=w, min_periods=1).std().fillna(0.0)
            )

        new_cols[f"{col}_slope_{SLOPE_WINDOW}"] = group[col].transform(
            lambda s: s.rolling(window=SLOPE_WINDOW, min_periods=2).apply(
                _rolling_slope, raw=False
            )
        ).fillna(0.0)

    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)


def build_feature_table(df: pd.DataFrame, sensor_cols: Iterable[str]) -> pd.DataFrame:
    """
    Full feature engineering pipeline.
    """
    feat = add_unitwise_normalized_sensors(df, sensor_cols)
    feat = add_rolling_features(feat, sensor_cols)
    return feat
