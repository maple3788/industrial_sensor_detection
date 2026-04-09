from pathlib import Path

import pandas as pd

from src.config import (
    CONSECUTIVE_ALERTS,
    DEGRADATION_HORIZON,
    RESULTS_DIR,
    SCORE_THRESHOLD_QUANTILE,
    UNIT_EARLY_WARNING_HORIZONS,
    WARMUP_CYCLES,
)
from src.data_loader import load_cmapss_fd001
from src.evaluation import (
    add_unit_early_warning_flags,
    evaluate_early_warning,
    evaluate_proxy_classification,
    summarize_unit_metrics,
)
from src.features import build_feature_table
from src.model import IsolationForestModel
from src.preprocessing import add_degradation_proxy_label, drop_constant_sensors, filter_short_units
from src.visualization import plot_anomaly_scores, plot_lead_time_hist, plot_unit_sensor_trends


def _ensure_dirs() -> None:
    for d in [Path("data"), Path("data/raw"), Path("data/processed"), RESULTS_DIR, Path("notebooks")]:
        d.mkdir(parents=True, exist_ok=True)


def _select_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {
        "unit_id",
        "cycle",
        "rul",
        "is_degrading",
        "anomaly_score",
        "anomaly_flag",
        "anomaly_flag_raw",
    }
    return [c for c in df.columns if c not in exclude]


def _apply_consecutive_alert_rule(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """
    Convert candidate anomaly points into persistent alerts:
    alert at cycle t only if last k candidate flags are all 1 within each unit.
    """
    if k <= 1:
        out = df.copy()
        out["anomaly_flag"] = out["anomaly_flag_candidate"].astype(int)
        return out

    out = df.sort_values(["unit_id", "cycle"]).copy()
    rolling_hits = out.groupby("unit_id")["anomaly_flag_candidate"].transform(
        lambda s: s.rolling(window=k, min_periods=k).sum()
    )
    out["anomaly_flag"] = (rolling_hits >= k).astype(int)
    return out


def run_pipeline() -> None:
    _ensure_dirs()
    print("Loading CMAPSS FD001...")
    train_df, test_df = load_cmapss_fd001()

    print("Preprocessing...")
    train_df = filter_short_units(train_df)
    test_df = filter_short_units(test_df)

    # Fit active sensor selection on train and align test columns.
    train_df, active_sensors = drop_constant_sensors(train_df)
    keep_cols = [c for c in train_df.columns if c.startswith("sensor_")]
    static_cols = [c for c in train_df.columns if not c.startswith("sensor_")]
    test_df = test_df[static_cols + [c for c in keep_cols if c in test_df.columns]].copy()

    train_df = add_degradation_proxy_label(train_df, horizon=DEGRADATION_HORIZON)
    test_df = add_degradation_proxy_label(test_df, horizon=DEGRADATION_HORIZON)

    print("Feature engineering...")
    train_feat = build_feature_table(train_df, active_sensors)
    test_feat = build_feature_table(test_df, active_sensors)

    feature_cols = _select_feature_columns(train_feat)
    model = IsolationForestModel.create_default(feature_cols)

    print("Training Isolation Forest...")
    model.fit(train_feat)

    print("Scoring train/test...")
    scored_train = model.score(train_feat)
    scored_test = model.score(test_feat)

    # Use score quantile threshold on train and mask early warm-up cycles.
    train_alert_region = scored_train["cycle"] > WARMUP_CYCLES
    score_threshold = scored_train.loc[train_alert_region, "anomaly_score"].quantile(
        SCORE_THRESHOLD_QUANTILE
    )
    scored_train["anomaly_flag_candidate"] = (
        (scored_train["cycle"] > WARMUP_CYCLES)
        & (scored_train["anomaly_score"] >= score_threshold)
    ).astype(int)
    scored_test["anomaly_flag_candidate"] = (
        (scored_test["cycle"] > WARMUP_CYCLES)
        & (scored_test["anomaly_score"] >= score_threshold)
    ).astype(int)
    scored_train = _apply_consecutive_alert_rule(scored_train, k=CONSECUTIVE_ALERTS)
    scored_test = _apply_consecutive_alert_rule(scored_test, k=CONSECUTIVE_ALERTS)

    print("Evaluating proxy metrics...")
    train_metrics = evaluate_proxy_classification(scored_train)
    test_metrics = evaluate_proxy_classification(scored_test)
    lead_time_df = evaluate_early_warning(scored_test, warmup_cycles=WARMUP_CYCLES)
    lead_time_df = add_unit_early_warning_flags(
        lead_time_df, horizons=UNIT_EARLY_WARNING_HORIZONS
    )
    unit_metrics = summarize_unit_metrics(
        lead_time_df, horizons=UNIT_EARLY_WARNING_HORIZONS
    )

    print("Saving artifacts...")
    scored_train.to_csv("data/processed/train_scored_fd001.csv", index=False)
    scored_test.to_csv("data/processed/test_scored_fd001.csv", index=False)
    lead_time_df.to_csv("results/lead_time_summary.csv", index=False)

    with open("results/metrics.txt", "w", encoding="utf-8") as f:
        f.write("Proxy classification metrics (degradation zone as pseudo-anomaly)\n")
        f.write("Train:\n")
        for k, v in train_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
        f.write("Test:\n")
        for k, v in test_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
        f.write("\n")
        f.write(
            f"Alert threshold strategy: anomaly_score >= train {SCORE_THRESHOLD_QUANTILE:.2f} quantile "
            f"with warm-up cycles <= {WARMUP_CYCLES} excluded from alerts.\n"
        )
        f.write(
            f"Temporal persistence strategy: require {CONSECUTIVE_ALERTS} consecutive candidate anomalies.\n"
        )
        f.write(
            "Note: This is proxy evaluation, not true labeled anomaly detection. "
            "In production, use maintenance events/failure logs as ground truth.\n"
        )
    with open("results/unit_metrics.txt", "w", encoding="utf-8") as f:
        f.write("Unit-level early warning metrics\n")
        f.write(
            "Primary production KPI: caught_before_failure_rate "
            "(fraction of units alerted before final cycle).\n"
        )
        f.write(
            "Definition: unit is counted as early-warning@H if first alert occurs at least H cycles "
            "before the unit's final observed cycle.\n"
        )
        f.write(
            f"Horizons (cycles): {', '.join(str(h) for h in UNIT_EARLY_WARNING_HORIZONS)}\n"
        )
        for k, v in unit_metrics.items():
            if isinstance(v, float):
                f.write(f"{k}: {v:.4f}\n")
            else:
                f.write(f"{k}: {v}\n")

    # Create interview-friendly plots for one representative unit.
    sample_unit = int(scored_test["unit_id"].min())
    preview_sensors = active_sensors[:3]
    plot_unit_sensor_trends(
        scored_test,
        unit_id=sample_unit,
        sensors=preview_sensors,
        output_path=Path("results/unit_sensor_trends.png"),
    )
    plot_anomaly_scores(
        scored_test,
        unit_id=sample_unit,
        output_path=Path("results/unit_anomaly_scores.png"),
        proxy_label=True,
    )
    plot_lead_time_hist(lead_time_df, output_path=Path("results/lead_time_hist.png"))

    print("Done.")
    print(f"Active sensors used: {len(active_sensors)}")
    print(f"Score threshold: {score_threshold:.6f} (quantile={SCORE_THRESHOLD_QUANTILE})")
    print(f"Warm-up cycles excluded from alerts: <= {WARMUP_CYCLES}")
    print(f"Consecutive anomalies required: {CONSECUTIVE_ALERTS}")
    print("Saved:")
    print("- data/processed/train_scored_fd001.csv")
    print("- data/processed/test_scored_fd001.csv")
    print("- results/metrics.txt")
    print("- results/unit_metrics.txt")
    print("- results/lead_time_summary.csv")
    print("- results/unit_sensor_trends.png")
    print("- results/unit_anomaly_scores.png")
    print("- results/lead_time_hist.png")
