from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TARGET_COL = "Active Power (kW)"
TURBINE_COL = "Wind Turbine Name"
TIME_COL = "Time"
STATUS_COL = "Wind Turbine Status"
AVG_WIND_COL = "30-Second Average Wind Speed (m/s)"
INST_WIND_COL = "Instantaneous Wind Speed (m/s)"
DIR_COL = "Wind Direction Angle (°)"
AVG_DIR_COL = "60-Second Average Wind Direction Angle (°)"


def read_scada_csv(path: str | Path) -> pd.DataFrame:
    """Read challenge CSV files while handling the UTF-8 BOM in the header."""
    return pd.read_csv(path, encoding="utf-8-sig")


def engineer_features(
    df: pd.DataFrame,
    raw_cols: list[str],
    expected_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build model features from raw SCADA columns.

    Wind speed and direction columns keep physical-unit names in the challenge files,
    but the released values are normalized to [0, 1]. Direction trigonometric
    encodings and wind calibration bins therefore use unit-cycle values.
    """
    features = pd.DataFrame(index=df.index)
    for col in raw_cols:
        features[col] = pd.to_numeric(df[col], errors="coerce")

    time = pd.to_datetime(df[TIME_COL])
    minute = time.dt.hour * 60 + time.dt.minute
    day = time.dt.dayofyear
    features["hour_sin"] = np.sin(2 * np.pi * minute / 1440.0)
    features["hour_cos"] = np.cos(2 * np.pi * minute / 1440.0)
    features["day_sin"] = np.sin(2 * np.pi * day / 366.0)
    features["day_cos"] = np.cos(2 * np.pi * day / 366.0)
    features["horizon_index"] = horizon_index_per_turbine(df)

    if INST_WIND_COL in features and AVG_WIND_COL in features:
        denom = features[AVG_WIND_COL].replace(0, np.nan)
        features["wind_delta"] = features[INST_WIND_COL] - features[AVG_WIND_COL]
        features["wind_ratio"] = (features[INST_WIND_COL] / denom).replace(
            [np.inf, -np.inf], np.nan
        )
        features["avg_wind_sq"] = features[AVG_WIND_COL] ** 2
        features["avg_wind_cube"] = features[AVG_WIND_COL] ** 3

    for col in [DIR_COL, AVG_DIR_COL]:
        if col in features:
            safe = safe_name(col)
            features[f"{safe}_sin"] = np.sin(2 * np.pi * features[col])
            features[f"{safe}_cos"] = np.cos(2 * np.pi * features[col])

    if DIR_COL in features and AVG_DIR_COL in features:
        delta = features[DIR_COL] - features[AVG_DIR_COL]
        features["direction_delta_sin"] = np.sin(2 * np.pi * delta)
        features["direction_delta_cos"] = np.cos(2 * np.pi * delta)

    if "Power Factor" in features and "Power Factor Setpoint" in features:
        features["power_factor_delta"] = (
            features["Power Factor"] - features["Power Factor Setpoint"]
        )

    add_farm_context(df, features)
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if expected_cols is not None:
        for col in expected_cols:
            if col not in features:
                features[col] = 0.0
        features = features[expected_cols]
        return features.astype("float32"), expected_cols

    cols = list(features.columns)
    return features.astype("float32"), cols


def add_farm_context(df: pd.DataFrame, features: pd.DataFrame) -> None:
    time = pd.to_datetime(df[TIME_COL])
    if AVG_WIND_COL in features:
        grouped = features.groupby(time)[AVG_WIND_COL]
        mean = grouped.transform("mean")
        features["farm_mean_wind_speed"] = mean
        features["farm_std_wind_speed"] = grouped.transform("std").fillna(0.0)
        features["farm_min_wind_speed"] = grouped.transform("min")
        features["farm_max_wind_speed"] = grouped.transform("max")
        features["turbine_wind_minus_farm_mean"] = features[AVG_WIND_COL] - mean
        features["turbine_wind_rank"] = grouped.rank(pct=True)

    if AVG_DIR_COL in features:
        sin_dir = np.sin(2 * np.pi * features[AVG_DIR_COL])
        cos_dir = np.cos(2 * np.pi * features[AVG_DIR_COL])
        features["farm_mean_direction_sin"] = sin_dir.groupby(time).transform("mean")
        features["farm_mean_direction_cos"] = cos_dir.groupby(time).transform("mean")


def horizon_index_per_turbine(df: pd.DataFrame) -> np.ndarray:
    helper = pd.DataFrame(
        {
            "_idx": df.index,
            "_turbine": df[TURBINE_COL].to_numpy(),
            "_time": pd.to_datetime(df[TIME_COL]).to_numpy(),
        }
    ).sort_values(["_turbine", "_time", "_idx"])
    helper["_rank"] = helper.groupby("_turbine").cumcount() + 1
    helper["_horizon"] = ((helper["_rank"] - 1) % 288 + 1) / 288.0
    return helper.set_index("_idx")["_horizon"].reindex(df.index).to_numpy()


def safe_name(name: str) -> str:
    cleaned = []
    for char in name.lower():
        if char.isalnum():
            cleaned.append(char)
        else:
            cleaned.append("_")
    return "_".join("".join(cleaned).split("_"))
