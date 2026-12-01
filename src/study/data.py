from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    AVG_WIND_COL,
    NON_INPUT_COLS,
    STATUS_COL,
    status_to_index,
)
from .features import TARGET_COL, TIME_COL, TURBINE_COL, engineer_features, read_scada_csv


@dataclass
class FarmPreparedData:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    test_template_df: pd.DataFrame
    visible_feature_df: pd.DataFrame
    full_feature_df: pd.DataFrame
    test_feature_df: pd.DataFrame
    visible_cols: list[str]
    full_cols: list[str]
    turbines: list[int]
    target_scale: float
    train_pack: "AlignedPack"
    test_pack: "AlignedPack"


@dataclass
class AlignedPack:
    times: pd.DatetimeIndex
    turbines: list[int]
    x_visible: np.ndarray | None
    x_full: np.ndarray | None
    y: np.ndarray | None
    status_idx: np.ndarray
    wind_raw: np.ndarray
    row_lookup: pd.DataFrame


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype("float32")

def prepare_farm_data(
    farm: str,
    cfg: dict[str, object],
    args: argparse.Namespace,
) -> FarmPreparedData:
    data_dir = Path(args.data_dir)
    train_df = read_scada_csv(data_dir / str(cfg["train"]))
    test_path = data_dir / str(cfg["test"])
    test_df = read_scada_csv(test_path)
    test_template_df = read_submission_template(test_path)
    train_df[TIME_COL] = pd.to_datetime(train_df[TIME_COL])
    test_df[TIME_COL] = pd.to_datetime(test_df[TIME_COL])

    visible_raw_cols = [
        col for col in test_df.columns if col in train_df.columns and col not in NON_INPUT_COLS
    ]
    privileged = list(args.privileged_features)
    if any(col in visible_raw_cols for col in privileged):
        raise ValueError("A privileged variable is already test-visible")
    if any(col not in train_df for col in privileged):
        raise ValueError("Missing required privileged variable")
    full_raw_cols = visible_raw_cols + privileged
    visible_feature_df, visible_cols = engineer_features(train_df, visible_raw_cols)
    full_feature_df, full_cols = engineer_features(train_df, full_raw_cols)
    test_feature_df, _ = engineer_features(test_df, visible_raw_cols, expected_cols=visible_cols)

    turbines = sorted(train_df[TURBINE_COL].unique().astype(int).tolist())
    target_scale = float(train_df[TARGET_COL].quantile(0.995))
    if not np.isfinite(target_scale) or target_scale <= 0:
        target_scale = float(max(train_df[TARGET_COL].max(), 1.0))

    train_pack = align_pack(
        train_df,
        turbines,
        visible_feature_df,
        full_feature_df,
        target_col=TARGET_COL,
    )
    test_pack = align_pack(
        test_df,
        turbines,
        test_feature_df,
        None,
        target_col=None,
    )
    return FarmPreparedData(
        train_df=train_df,
        test_df=test_df,
        test_template_df=test_template_df,
        visible_feature_df=visible_feature_df,
        full_feature_df=full_feature_df,
        test_feature_df=test_feature_df,
        visible_cols=visible_cols,
        full_cols=full_cols,
        turbines=turbines,
        target_scale=target_scale,
        train_pack=train_pack,
        test_pack=test_pack,
    )


def read_submission_template(path: Path) -> pd.DataFrame:
    template = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )
    if template.columns[-1] != TARGET_COL:
        raise ValueError(
            f"Expected final column in {path} to be {TARGET_COL!r}, "
            f"got {template.columns[-1]!r}."
        )
    return template


def align_pack(
    df: pd.DataFrame,
    turbines: list[int],
    visible_features: pd.DataFrame,
    full_features: pd.DataFrame | None,
    target_col: str | None,
) -> AlignedPack:
    sort_df = df[[TIME_COL, TURBINE_COL]].copy()
    sort_df["_row"] = np.arange(len(df))
    sort_df = sort_df.sort_values([TIME_COL, TURBINE_COL])

    counts = sort_df.groupby(TIME_COL)[TURBINE_COL].nunique()
    full_times = counts[counts == len(turbines)].index
    mask = sort_df[TIME_COL].isin(full_times)
    sort_df = sort_df[mask]
    expected = pd.MultiIndex.from_product([full_times, turbines], names=[TIME_COL, TURBINE_COL])
    observed = pd.MultiIndex.from_frame(sort_df[[TIME_COL, TURBINE_COL]])
    sort_df = sort_df.set_index(observed).reindex(expected)
    if sort_df["_row"].isna().any():
        sort_df = sort_df.dropna(subset=["_row"])
    row_ids = sort_df["_row"].astype(int).to_numpy()
    times = pd.DatetimeIndex(sort_df.index.get_level_values(TIME_COL).unique())
    n_time = len(times)
    n_turb = len(turbines)

    x_visible = visible_features.iloc[row_ids].to_numpy("float32").reshape(
        n_time, n_turb, -1
    )
    x_full = None
    if full_features is not None:
        x_full = full_features.iloc[row_ids].to_numpy("float32").reshape(n_time, n_turb, -1)

    y = None
    if target_col is not None:
        y = df.iloc[row_ids][target_col].to_numpy("float32").reshape(n_time, n_turb)

    status = df.iloc[row_ids][STATUS_COL].to_numpy().reshape(n_time, n_turb)
    wind = df.iloc[row_ids][AVG_WIND_COL].to_numpy("float32").reshape(n_time, n_turb)
    row_lookup = pd.DataFrame(
        {
            "_row": row_ids,
            TIME_COL: sort_df.index.get_level_values(TIME_COL),
            TURBINE_COL: sort_df.index.get_level_values(TURBINE_COL),
        }
    )
    return AlignedPack(
        times=times,
        turbines=turbines,
        x_visible=x_visible,
        x_full=x_full,
        y=y,
        status_idx=status_to_index(status),
        wind_raw=wind,
        row_lookup=row_lookup,
    )

def contiguous_segments(times: pd.DatetimeIndex) -> list[tuple[int, int]]:
    if len(times) == 0:
        return []
    diffs = pd.Series(times).diff().dt.total_seconds().to_numpy()
    starts = [0]
    for idx in range(1, len(times)):
        if diffs[idx] != 600.0:
            starts.append(idx)
    starts.append(len(times))
    return [(starts[i], starts[i + 1]) for i in range(len(starts) - 1)]


def window_starts_from_segments(
    segments: list[tuple[int, int]],
    horizon: int,
    stride: int,
) -> list[int]:
    starts = []
    for start, end in segments:
        if end - start < horizon:
            continue
        starts.extend(range(start, end - horizon + 1, stride))
    return starts


def maybe_sample_windows(
    starts: list[int],
    max_windows: int,
    random_state: int,
) -> list[int]:
    if max_windows <= 0 or len(starts) <= max_windows:
        return starts
    rng = random.Random(random_state)
    sampled = rng.sample(starts, max_windows)
    return sorted(sampled)


def fit_scaler(x: np.ndarray, starts: list[int], horizon: int) -> Standardizer:
    chunks = [x[start : start + horizon] for start in starts]
    flat = np.concatenate(chunks, axis=0).reshape(-1, x.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return Standardizer(mean=mean.astype("float32"), std=std.astype("float32"))
