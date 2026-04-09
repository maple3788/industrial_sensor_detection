from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_unit_sensor_trends(
    df: pd.DataFrame, unit_id: int, sensors: list[str], output_path: Path
) -> None:
    unit = df[df["unit_id"] == unit_id].sort_values("cycle")
    plt.figure(figsize=(12, 6))
    for col in sensors:
        plt.plot(unit["cycle"], unit[col], label=col, linewidth=1.2)
    plt.title(f"Unit {unit_id}: Sensor trends")
    plt.xlabel("Cycle")
    plt.ylabel("Sensor value")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_anomaly_scores(
    df: pd.DataFrame, unit_id: int, output_path: Path, proxy_label: bool = True
) -> None:
    unit = df[df["unit_id"] == unit_id].sort_values("cycle")
    plt.figure(figsize=(12, 6))
    plt.plot(unit["cycle"], unit["anomaly_score"], label="Anomaly score", linewidth=1.4)

    anom = unit[unit["anomaly_flag"] == 1]
    plt.scatter(
        anom["cycle"],
        anom["anomaly_score"],
        color="red",
        s=24,
        label="Predicted anomaly",
        alpha=0.8,
    )

    if proxy_label and "is_degrading" in unit.columns:
        degr = unit[unit["is_degrading"] == 1]
        if not degr.empty:
            start = degr["cycle"].min()
            plt.axvspan(start, unit["cycle"].max(), color="orange", alpha=0.18, label="Degradation zone (proxy)")

    plt.title(f"Unit {unit_id}: Isolation Forest anomaly score")
    plt.xlabel("Cycle")
    plt.ylabel("Score (higher = more anomalous)")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_lead_time_hist(summary_df: pd.DataFrame, output_path: Path) -> None:
    valid = summary_df["lead_time_cycles"].dropna()
    plt.figure(figsize=(8, 5))
    plt.hist(valid, bins=20, edgecolor="black")
    plt.title("Distribution of early warning lead time")
    plt.xlabel("Lead time (cycles before final observation)")
    plt.ylabel("Unit count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
