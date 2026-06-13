from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    AVG_WIND_COL,
    FARM_SEED_OFFSETS,
    INST_WIND_COL,
    MATCH_WIND_BINS,
    NUM_STATUS_CODES,
    STATUS_COL,
    TARGET_COL,
    TIME_COL,
    TURBINE_COL,
    safe_name,
    status_to_index,
)
from data import AlignedPack, FarmPreparedData, Standardizer, contiguous_segments, window_starts_from_segments
from model import TeacherGuidedStatusGatedTCN, predict_window


@dataclass
class ValidationResult:
    metrics: dict[str, object]
    predictions: pd.DataFrame


@dataclass
class ValidationWindow:
    label: str
    start: int
    end: int
    match_score: float | None = None


def evaluate_validation_window(
    farm: str,
    data: FarmPreparedData,
    model: "TeacherGuidedStatusGatedTCN",
    visible_scaler: Standardizer,
    window: ValidationWindow,
    args: argparse.Namespace,
    device: Any,
) -> ValidationResult:
    val_pred = predict_window(
        data.train_pack,
        model,
        "visible",
        visible_scaler,
        window.start,
        args,
        device,
        data.target_scale,
    )
    actual = data.train_pack.y[window.start : window.end]
    pred_kw = val_pred.copy()
    if args.hard_status_gate:
        status = data.train_pack.status_idx[window.start : window.end]
        pred_kw[status != status_to_index(8)] = 0.0
    err = pred_kw - actual
    bias = float(np.mean(err))
    corrected_err = (pred_kw - bias) - actual
    metrics = {
        "farm": farm,
        "validation_window": window.label,
        "validation_start_idx": int(window.start),
        "validation_end_idx": int(window.end),
        "validation_start_time": data.train_pack.times[window.start],
        "validation_end_time": data.train_pack.times[window.end - 1],
        "validation_match_score": window.match_score,
        "rows": int(actual.size),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": bias,
        "mae_bias_corrected": float(np.mean(np.abs(corrected_err))),
        "rmse_bias_corrected": float(np.sqrt(np.mean(corrected_err**2))),
        "bias_correction_kw": -bias,
        "hidden_size": int(args.hidden_size),
        "stride": int(args.stride),
        "teacher_epochs": int(args.teacher_epochs),
        "student_epochs": int(args.student_epochs),
        "distill_weight": float(args.distill_weight),
        "regime_weight": float(args.regime_weight),
        "smooth_weight": float(args.smooth_weight),
        "bias_head": bool(args.bias_head),
        "hard_status_gate": bool(args.hard_status_gate),
        "random_state": int(args.random_state),
        "reseed_phases": bool(args.reseed_phases),
        "validation_seed": int(
            args.random_state + FARM_SEED_OFFSETS[farm] if args.reseed_phases else args.random_state
        ),
    }
    metrics.update(validation_window_diagnostics(data, window, args.horizon))
    predictions = build_validation_predictions(
        farm,
        data,
        window.label,
        window.start,
        args.horizon,
        pred_kw,
    )
    return ValidationResult(metrics=metrics, predictions=predictions)


def build_validation_predictions(
    farm: str,
    data: FarmPreparedData,
    validation_label: str,
    val_start: int,
    horizon: int,
    pred_kw: np.ndarray,
) -> pd.DataFrame:
    n_turbines = len(data.train_pack.turbines)
    lookup_start = val_start * n_turbines
    lookup_end = (val_start + horizon) * n_turbines
    lookup = data.train_pack.row_lookup.iloc[lookup_start:lookup_end].copy()
    row_ids = lookup["_row"].to_numpy()

    out_cols = [
        TURBINE_COL,
        TIME_COL,
        STATUS_COL,
        AVG_WIND_COL,
        INST_WIND_COL,
        TARGET_COL,
    ]
    out_cols = [col for col in out_cols if col in data.train_df.columns]
    out = data.train_df.iloc[row_ids][out_cols].copy()
    out.insert(0, "farm", farm)
    out.insert(1, "validation_window", validation_label)
    out["prediction"] = pred_kw.reshape(-1)
    out["error"] = out["prediction"] - out[TARGET_COL]
    out["abs_error"] = out["error"].abs()
    out["squared_error"] = out["error"] ** 2
    out["horizon_idx"] = np.repeat(np.arange(1, horizon + 1), n_turbines)
    return out


def select_validation_windows(
    data: FarmPreparedData,
    args: argparse.Namespace,
) -> list[ValidationWindow]:
    last_window = current_validation_window(data.train_pack, args)
    matched_window = match_test_distribution_window(data, args)
    return [matched_window, last_window]


def current_validation_window(pack: AlignedPack, args: argparse.Namespace) -> ValidationWindow:
    segments = contiguous_segments(pack.times)
    for start, end in reversed(segments):
        if end - start >= args.horizon:
            val_start = end - args.horizon
            return ValidationWindow(label="last288", start=val_start, end=end)
    raise RuntimeError("No complete validation horizon found.")


def match_test_distribution_window(
    data: FarmPreparedData,
    args: argparse.Namespace,
) -> ValidationWindow:
    stride = max(1, int(args.validation_match_stride))
    starts = window_starts_from_segments(
        contiguous_segments(data.train_pack.times),
        args.horizon,
        stride,
    )
    if not starts:
        raise RuntimeError("No complete training windows are available for validation matching.")

    target_signature = validation_distribution_signature(data.test_pack, 0, args.horizon)
    best_start = starts[0]
    best_score = math.inf
    for start in starts:
        signature = validation_distribution_signature(data.train_pack, start, args.horizon)
        score = float(np.sqrt(np.mean((signature - target_signature) ** 2)))
        if score < best_score:
            best_start = start
            best_score = score
    return ValidationWindow(
        label="matched288",
        start=best_start,
        end=best_start + args.horizon,
        match_score=best_score,
    )


def validation_distribution_signature(
    pack: AlignedPack,
    start: int,
    horizon: int,
) -> np.ndarray:
    end = start + horizon
    status = pack.status_idx[start:end]
    wind = np.nan_to_num(pack.wind_raw[start:end], nan=0.0)
    flat_status = status.reshape(-1).astype(int)
    flat_wind = wind.reshape(-1)
    status8_mask = status == status_to_index(8)
    wind8 = wind[status8_mask]

    status_hist = np.bincount(
        np.clip(flat_status, 0, NUM_STATUS_CODES - 1),
        minlength=NUM_STATUS_CODES,
    ).astype("float32")
    status_hist /= max(float(status_hist.sum()), 1.0)

    wind_hist = histogram_fraction(flat_wind, MATCH_WIND_BINS)
    wind8_hist = histogram_fraction(wind8, MATCH_WIND_BINS)
    scalar = np.array(
        [
            float(status8_mask.mean()),
            float(flat_wind.mean()),
            float(flat_wind.std()),
            float(flat_wind.max()) if flat_wind.size else 0.0,
            float(wind8.mean()) if wind8.size else 0.0,
            float(wind8.std()) if wind8.size else 0.0,
            float(wind8.max()) if wind8.size else 0.0,
        ],
        dtype="float32",
    )

    horizon_parts = []
    chunk_size = max(1, horizon // 6)
    for chunk_start in range(0, horizon, chunk_size):
        chunk_end = min(horizon, chunk_start + chunk_size)
        chunk_wind = wind[chunk_start:chunk_end]
        chunk_status8 = status8_mask[chunk_start:chunk_end]
        chunk_wind8 = chunk_wind[chunk_status8]
        horizon_parts.extend(
            [
                float(chunk_wind.mean()) if chunk_wind.size else 0.0,
                float(chunk_status8.mean()) if chunk_status8.size else 0.0,
                float(chunk_wind8.mean()) if chunk_wind8.size else 0.0,
            ]
        )
    horizon_features = np.array(horizon_parts, dtype="float32")

    return np.concatenate(
        [
            1.5 * status_hist,
            1.0 * wind_hist,
            2.0 * wind8_hist,
            1.5 * scalar,
            1.0 * horizon_features,
        ]
    ).astype("float32")


def histogram_fraction(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros(len(bins) - 1, dtype="float32")
    hist, _ = np.histogram(values, bins=bins)
    hist = hist.astype("float32")
    return hist / max(float(hist.sum()), 1.0)


def validation_window_diagnostics(
    data: FarmPreparedData,
    window: ValidationWindow,
    horizon: int,
) -> dict[str, float]:
    validation_summary = distribution_summary(data.train_pack, window.start, horizon)
    test_summary = distribution_summary(data.test_pack, 0, horizon)
    diagnostics = {}
    for key, value in validation_summary.items():
        diagnostics[f"validation_{key}"] = value
    for key, value in test_summary.items():
        diagnostics[f"test_{key}"] = value
    return diagnostics


def distribution_summary(
    pack: AlignedPack,
    start: int,
    horizon: int,
) -> dict[str, float]:
    end = start + horizon
    status = pack.status_idx[start:end]
    wind = np.nan_to_num(pack.wind_raw[start:end], nan=0.0)
    status8_mask = status == status_to_index(8)
    wind8 = wind[status8_mask]
    return {
        "status8_ratio": float(status8_mask.mean()),
        "avg_wind_mean": float(wind.mean()),
        "avg_wind_p95": safe_quantile(wind, 0.95),
        "avg_wind_max": float(wind.max()) if wind.size else 0.0,
        "status8_wind_mean": float(wind8.mean()) if wind8.size else 0.0,
        "status8_wind_p95": safe_quantile(wind8, 0.95),
        "status8_wind_max": float(wind8.max()) if wind8.size else 0.0,
    }


def safe_quantile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return 0.0
    return float(np.quantile(values, q))

def flatten_prediction_to_rows(
    pack: AlignedPack,
    pred_matrix: np.ndarray,
    original_df: pd.DataFrame,
) -> np.ndarray:
    values = np.full(len(original_df), np.nan, dtype="float32")
    lookup = pack.row_lookup.copy()
    lookup["_pred"] = pred_matrix.reshape(-1)
    values[lookup["_row"].to_numpy()] = lookup["_pred"].to_numpy()
    if np.isnan(values).any():
        values = pd.Series(values).fillna(method="ffill").fillna(method="bfill").to_numpy()
    return values


def save_validation_diagnostics(validation_df: pd.DataFrame, output_dir: Path) -> None:
    validation_df.to_csv(output_dir / "validation_predictions.csv", index=False)
    if "validation_window" in validation_df.columns:
        for label, group in validation_df.groupby("validation_window", dropna=False):
            group.to_csv(
                output_dir / f"validation_predictions_{safe_name(str(label))}.csv",
                index=False,
            )
    grouped_metrics(validation_df, [TURBINE_COL]).to_csv(
        output_dir / "validation_by_turbine.csv", index=False
    )
    grouped_metrics(validation_df, [STATUS_COL]).to_csv(
        output_dir / "validation_by_status.csv", index=False
    )

    with_horizon = validation_df.copy()
    with_horizon["horizon_bin"] = pd.cut(
        with_horizon["horizon_idx"],
        bins=[0, 48, 96, 144, 192, 240, 288],
        include_lowest=True,
    ).astype(str)
    grouped_metrics(with_horizon, ["horizon_bin"]).to_csv(
        output_dir / "validation_by_horizon.csv", index=False
    )

    if AVG_WIND_COL in validation_df.columns:
        with_wind = validation_df.copy()
        with_wind["wind_bin"] = pd.cut(
            with_wind[AVG_WIND_COL],
            bins=np.linspace(with_wind[AVG_WIND_COL].min(), with_wind[AVG_WIND_COL].max(), 11),
            include_lowest=True,
        ).astype(str)
        grouped_metrics(with_wind, ["wind_bin"]).to_csv(
            output_dir / "validation_by_wind_bin.csv", index=False
        )

    validation_df.sort_values("abs_error", ascending=False).head(200).to_csv(
        output_dir / "validation_top_errors.csv", index=False
    )
    if "validation_window" in validation_df.columns:
        for label, group in validation_df.groupby("validation_window", dropna=False):
            group.sort_values("abs_error", ascending=False).head(200).to_csv(
                output_dir / f"validation_top_errors_{safe_name(str(label))}.csv",
                index=False,
            )


def grouped_metrics(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    base_cols = ["farm"]
    if "validation_window" in df.columns and "validation_window" not in group_cols:
        base_cols.append("validation_window")
    full_group_cols = [*base_cols, *group_cols]
    for key, group in df.groupby(full_group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = {}
        for col, value in zip(full_group_cols, key):
            row[col] = value
        row["rows"] = len(group)
        row["mae"] = group["abs_error"].mean()
        row["rmse"] = group["squared_error"].mean() ** 0.5
        row["bias"] = group["error"].mean()
        row["actual_mean"] = group[TARGET_COL].mean()
        row["prediction_mean"] = group["prediction"].mean()
        rows.append(row)
    sort_cols = [*base_cols, "mae"]
    sort_ascending = [True] * len(base_cols) + [False]
    return pd.DataFrame(rows).sort_values(sort_cols, ascending=sort_ascending)
