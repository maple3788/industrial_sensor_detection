from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def evaluate_proxy_classification(df: pd.DataFrame) -> Dict[str, float]:
    """
    Evaluate anomaly score/flag against degradation proxy label.

    This is a proxy evaluation because CMAPSS does not provide explicit anomaly labels.
    """
    y_true = df["is_degrading"].to_numpy()
    y_score = df["anomaly_score"].to_numpy()
    y_pred = df["anomaly_flag"].to_numpy()

    metrics: Dict[str, float] = {}
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["avg_precision"] = float(average_precision_score(y_true, y_score))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["avg_precision"] = float("nan")

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    metrics["precision"] = float(precision)
    metrics["recall"] = float(recall)
    metrics["f1"] = float(f1)
    return metrics


def evaluate_early_warning(df: pd.DataFrame, warmup_cycles: int = 0) -> pd.DataFrame:
    """
    Unit-level early warning summary:
    - first predicted anomaly cycle
    - lead time before end-of-life
    """
    rows = []
    for unit_id, grp in df.groupby("unit_id"):
        grp = grp.sort_values("cycle")
        end_cycle = int(grp["cycle"].max())
        alert_region = grp["cycle"] > warmup_cycles
        anomaly_cycles = grp.loc[alert_region & (grp["anomaly_flag"] == 1), "cycle"]
        first_anomaly = int(anomaly_cycles.min()) if not anomaly_cycles.empty else np.nan
        lead_time = (end_cycle - first_anomaly) if not np.isnan(first_anomaly) else np.nan
        rows.append(
            {
                "unit_id": int(unit_id),
                "end_cycle": end_cycle,
                "first_anomaly_cycle": first_anomaly,
                "lead_time_cycles": lead_time,
                "warmup_cycles": warmup_cycles,
            }
        )
    return pd.DataFrame(rows)


def add_unit_early_warning_flags(
    lead_time_df: pd.DataFrame, horizons: tuple[int, ...]
) -> pd.DataFrame:
    """
    Add per-unit flags indicating if an alert arrived at least H cycles early.
    """
    out = lead_time_df.copy()
    # Direct production question: did we catch this unit before its end-of-life?
    out["caught_before_failure"] = (
        out["first_anomaly_cycle"].notna()
        & (out["first_anomaly_cycle"] < out["end_cycle"])
    ).astype(int)
    for h in horizons:
        out[f"alert_at_least_{h}_cycles_early"] = (
            out["lead_time_cycles"] >= h
        ).fillna(False).astype(int)
    out["alerted_unit"] = out["first_anomaly_cycle"].notna().astype(int)
    return out


def summarize_unit_metrics(
    lead_time_df: pd.DataFrame, horizons: tuple[int, ...]
) -> Dict[str, float]:
    """
    Unit-level production-style metrics.
    """
    total_units = len(lead_time_df)
    alerted = int(lead_time_df["first_anomaly_cycle"].notna().sum())
    out: Dict[str, float] = {
        "total_units": float(total_units),
        "alerted_units": float(alerted),
        "alerted_unit_rate": float(alerted / total_units) if total_units else float("nan"),
    }
    if "caught_before_failure" in lead_time_df.columns and total_units:
        out["caught_before_failure_units"] = float(
            lead_time_df["caught_before_failure"].sum()
        )
        out["caught_before_failure_rate"] = float(
            lead_time_df["caught_before_failure"].mean()
        )

    lead = lead_time_df["lead_time_cycles"].dropna()
    out["lead_time_median"] = float(lead.median()) if not lead.empty else float("nan")
    out["lead_time_mean"] = float(lead.mean()) if not lead.empty else float("nan")

    for h in horizons:
        col = f"alert_at_least_{h}_cycles_early"
        if col in lead_time_df.columns and total_units:
            out[f"unit_early_warning_rate_at_{h}"] = float(lead_time_df[col].mean())
        else:
            out[f"unit_early_warning_rate_at_{h}"] = float("nan")
    return out
