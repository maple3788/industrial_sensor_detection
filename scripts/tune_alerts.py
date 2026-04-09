"""
Config-driven sweep for alert calibration on processed CMAPSS scores.

This script assumes `python main.py` has already generated:
- data/processed/train_scored_fd001.csv
- data/processed/test_scored_fd001.csv

It sweeps:
- train-score quantile threshold
- required consecutive anomalies (k)

Outputs:
- results/alert_sweep_results.csv
- results/alert_sweep_best_by_f1.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable

import pandas as pd

# Allow running as `python scripts/tune_alerts.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    PROCESSED_DIR,
    RESULTS_DIR,
    SWEEP_CONSECUTIVE_K,
    SWEEP_QUANTILES,
    WARMUP_CYCLES,
)
from src.evaluation import evaluate_proxy_classification


def _parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _apply_consecutive(flags: pd.Series, unit_ids: pd.Series, k: int) -> pd.Series:
    if k <= 1:
        return flags.astype(int)
    tmp = pd.DataFrame({"unit_id": unit_ids.to_numpy(), "flag": flags.to_numpy()})
    rolled = tmp.groupby("unit_id")["flag"].transform(lambda s: s.rolling(k, min_periods=k).sum())
    return (rolled >= k).astype(int)


def _build_alerts(
    df: pd.DataFrame,
    threshold: float,
    warmup_cycles: int,
    k: int,
) -> pd.DataFrame:
    out = df.sort_values(["unit_id", "cycle"]).copy()
    out["anomaly_flag_candidate"] = (
        (out["cycle"] > warmup_cycles) & (out["anomaly_score"] >= threshold)
    ).astype(int)
    out["anomaly_flag"] = _apply_consecutive(
        out["anomaly_flag_candidate"], out["unit_id"], k=k
    )
    return out


def _unit_alert_rate(df: pd.DataFrame) -> float:
    return float(df.groupby("unit_id")["anomaly_flag"].max().mean())


def run_sweep(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    quantiles: Iterable[float],
    ks: Iterable[int],
    warmup_cycles: int,
) -> pd.DataFrame:
    rows: list[dict] = []

    train_region = train_df[train_df["cycle"] > warmup_cycles]
    for q in quantiles:
        threshold = float(train_region["anomaly_score"].quantile(q))
        for k in ks:
            train_scored = _build_alerts(train_df, threshold, warmup_cycles, k)
            test_scored = _build_alerts(test_df, threshold, warmup_cycles, k)

            train_metrics = evaluate_proxy_classification(train_scored)
            test_metrics = evaluate_proxy_classification(test_scored)

            rows.append(
                {
                    "quantile": q,
                    "k_consecutive": k,
                    "score_threshold": threshold,
                    "train_precision": train_metrics["precision"],
                    "train_recall": train_metrics["recall"],
                    "train_f1": train_metrics["f1"],
                    "test_precision": test_metrics["precision"],
                    "test_recall": test_metrics["recall"],
                    "test_f1": test_metrics["f1"],
                    "test_alert_rate_rows": float(test_scored["anomaly_flag"].mean()),
                    "test_alert_rate_units": _unit_alert_rate(test_scored),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["test_f1", "test_recall", "test_precision"],
        ascending=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep alert threshold and consecutive-k.")
    parser.add_argument(
        "--quantiles",
        type=str,
        default=",".join(str(x) for x in SWEEP_QUANTILES),
        help="Comma-separated quantiles, e.g. 0.90,0.92,0.95",
    )
    parser.add_argument(
        "--k-values",
        type=str,
        default=",".join(str(x) for x in SWEEP_CONSECUTIVE_K),
        help="Comma-separated consecutive k values, e.g. 1,2,3",
    )
    parser.add_argument(
        "--warmup-cycles",
        type=int,
        default=WARMUP_CYCLES,
        help="Cycles <= warmup are excluded from alert candidates.",
    )
    parser.add_argument(
        "--min-test-precision",
        type=float,
        default=0.0,
        help="Optional precision floor for selecting best config.",
    )
    args = parser.parse_args()

    train_path = PROCESSED_DIR / "train_scored_fd001.csv"
    test_path = PROCESSED_DIR / "test_scored_fd001.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Missing processed scored files. Run `python main.py` first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    quantiles = _parse_float_list(args.quantiles)
    ks = _parse_int_list(args.k_values)

    results = run_sweep(
        train_df=train_df,
        test_df=test_df,
        quantiles=quantiles,
        ks=ks,
        warmup_cycles=args.warmup_cycles,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_all = RESULTS_DIR / "alert_sweep_results.csv"
    results.to_csv(out_all, index=False)

    valid = results[results["test_precision"] >= args.min_test_precision].copy()
    if valid.empty:
        valid = results.copy()
    out_best = RESULTS_DIR / "alert_sweep_best_by_f1.csv"
    valid.head(5).to_csv(out_best, index=False)

    print(f"Saved sweep table: {out_all}")
    print(f"Saved top configs: {out_best}")
    print("\nTop 5 configs by test F1:")
    print(valid.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
