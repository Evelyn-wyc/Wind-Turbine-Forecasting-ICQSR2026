from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import FARMS, NON_INPUT_COLS
from features import (
    AVG_WIND_COL,
    STATUS_COL,
    TARGET_COL,
    TIME_COL,
    TURBINE_COL,
    read_scada_csv,
)


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for farm, cfg in FARMS.items():
        print(f"[{farm}] reading data")
        train_df = read_scada_csv(data_dir / str(cfg["train"]))
        test_df = read_scada_csv(data_dir / str(cfg["test"]))
        visible_cols = infer_visible_columns(train_df, test_df)
        train_df["_time"] = pd.to_datetime(train_df[TIME_COL])
        test_df["_time"] = pd.to_datetime(test_df[TIME_COL])

        print(f"[{farm}] plotting status-power relation")
        plot_status_power(farm, train_df, output_dir)
        print(f"[{farm}] plotting wind-power by status")
        plot_wind_power_by_status(farm, train_df, output_dir, args.sample_rows)
        print(f"[{farm}] plotting wind-power by turbine")
        plot_wind_power_by_turbine(farm, train_df, output_dir, args.sample_rows)
        print(f"[{farm}] plotting train tail vs test inputs")
        plot_train_tail_vs_test(farm, train_df, test_df, visible_cols, output_dir)

    print(f"Saved report EDA figures to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the EDA figures used in the ICQSR technical report."
    )
    parser.add_argument("--data-dir", default=".", help="Directory containing challenge CSV files.")
    parser.add_argument(
        "--output-dir",
        default="report/fig",
        help="Directory for generated report figures.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=0,
        help="Maximum sampled rows per farm for scatter plots. 0 means plot all rows.",
    )
    return parser.parse_args()


def infer_visible_columns(train_df: pd.DataFrame, test_df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in test_df.columns
        if col in train_df.columns and col not in NON_INPUT_COLS
    ]


def maybe_sample(df: pd.DataFrame, sample_rows: int) -> pd.DataFrame:
    if sample_rows > 0 and len(df) > sample_rows:
        return df.sample(sample_rows, random_state=42)
    return df


def plot_status_power(farm: str, train_df: pd.DataFrame, output_dir: Path) -> None:
    stats = (
        train_df.groupby(STATUS_COL)[TARGET_COL]
        .agg(rows="count", mean="mean", median="median", p95=lambda x: x.quantile(0.95))
        .reset_index()
        .sort_values(STATUS_COL)
    )

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].bar(stats[STATUS_COL].astype(str), stats["rows"], color="#6c757d")
    axes[0].set_title(f"{farm} status frequency and power level")
    axes[0].set_ylabel("Rows")

    axes[1].plot(stats[STATUS_COL].astype(str), stats["mean"], marker="o", label="mean")
    axes[1].plot(stats[STATUS_COL].astype(str), stats["median"], marker="o", label="median")
    axes[1].plot(stats[STATUS_COL].astype(str), stats["p95"], marker="o", label="p95")
    axes[1].set_xlabel(STATUS_COL)
    axes[1].set_ylabel(TARGET_COL)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{farm}_status_power.png", dpi=150)
    plt.close(fig)


def plot_wind_power_by_status(
    farm: str,
    train_df: pd.DataFrame,
    output_dir: Path,
    sample_rows: int,
) -> None:
    wind_col = choose_wind_speed_col(train_df)
    sample_df = maybe_sample(train_df, sample_rows)

    fig, ax = plt.subplots(figsize=(9, 6))
    statuses = sorted(sample_df[STATUS_COL].dropna().unique())
    for status in statuses:
        part = sample_df[sample_df[STATUS_COL] == status]
        ax.scatter(
            part[wind_col],
            part[TARGET_COL],
            s=2,
            alpha=0.08 if status == 8 else 0.16,
            label=str(status),
            rasterized=True,
        )
    ax.set_title(f"{farm} wind-power scatter by status")
    ax.set_xlabel(wind_col)
    ax.set_ylabel(TARGET_COL)
    ax.legend(title=STATUS_COL, markerscale=4, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / f"{farm}_wind_power_by_status.png", dpi=150)
    plt.close(fig)


def plot_wind_power_by_turbine(
    farm: str,
    train_df: pd.DataFrame,
    output_dir: Path,
    sample_rows: int,
) -> None:
    wind_col = choose_wind_speed_col(train_df)
    sample_df = maybe_sample(train_df, sample_rows)

    fig, ax = plt.subplots(figsize=(9, 6))
    turbines = sorted(sample_df[TURBINE_COL].dropna().unique())
    cmap = plt.get_cmap("tab20", len(turbines))
    for idx, turbine in enumerate(turbines):
        part = sample_df[sample_df[TURBINE_COL] == turbine]
        ax.scatter(
            part[wind_col],
            part[TARGET_COL],
            s=2,
            alpha=0.06,
            color=cmap(idx),
            label=str(turbine),
            rasterized=True,
        )
    ax.set_title(f"{farm} wind-power scatter by turbine")
    ax.set_xlabel(wind_col)
    ax.set_ylabel(TARGET_COL)
    ax.legend(title="Turbine", markerscale=4, ncol=4, fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / f"{farm}_wind_power_by_turbine.png", dpi=150)
    plt.close(fig)


def plot_train_tail_vs_test(
    farm: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    visible_cols: list[str],
    output_dir: Path,
) -> None:
    train_tail_start = train_df["_time"].max() - pd.Timedelta(minutes=10 * 287)
    train_tail = train_df[train_df["_time"] >= train_tail_start]
    cols = [
        TARGET_COL,
        choose_wind_speed_col(train_df),
        STATUS_COL,
        "Power Factor",
        "Power Factor Setpoint",
        "Daily Availability (%)",
    ]
    cols = [
        col
        for col in cols
        if col in train_df.columns and (col == TARGET_COL or col in visible_cols)
    ]

    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 2.5 * len(cols)), sharex=False)
    if len(cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        train_series = train_tail.groupby("_time")[col].mean()
        ax.plot(train_series.index, train_series.values, label="train tail mean", color="#3b6ea8")
        if col != TARGET_COL and col in test_df.columns:
            test_series = test_df.groupby("_time")[col].mean()
            ax.plot(test_series.index, test_series.values, label="test known mean", color="#c84630")
        ax.set_ylabel(col)
        ax.legend(loc="upper right")

    axes[0].set_title(f"{farm} last train window vs future known inputs")
    fig.tight_layout()
    fig.savefig(output_dir / f"{farm}_train_tail_vs_test_known_inputs.png", dpi=150)
    plt.close(fig)


def choose_wind_speed_col(df: pd.DataFrame) -> str:
    if AVG_WIND_COL in df.columns:
        return AVG_WIND_COL
    for col in df.columns:
        if "Wind Speed" in col:
            return col
    raise ValueError("No wind speed column found.")


if __name__ == "__main__":
    main()
