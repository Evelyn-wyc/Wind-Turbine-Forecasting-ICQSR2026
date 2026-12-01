from __future__ import annotations

import numpy as np

from .features import (
    AVG_DIR_COL,
    AVG_WIND_COL,
    DIR_COL,
    INST_WIND_COL,
    STATUS_COL,
    TARGET_COL,
    TIME_COL,
    TURBINE_COL,
    safe_name,
)


FARMS = {
    "WF1": {"farm_id": 1, "train": "WF1_train.csv", "test": "WF1_test.csv"},
    "WF2": {"farm_id": 2, "train": "WF2_train.csv", "test": "WF2_test.csv"},
}

NON_INPUT_COLS = {TURBINE_COL, TIME_COL, TARGET_COL}
STATUS_OFFSET = 1
NUM_STATUS_CODES = 12
FARM_SEED_OFFSETS = {"WF1": 10000, "WF2": 20000}
PHASE_SEED_OFFSETS = {"validation": 0, "final": 5000}
MATCH_WIND_BINS = np.array(
    # Challenge wind-speed values are normalized to [0, 1] despite the m/s header.
    [0.0, 0.0634, 0.127, 0.190, 0.254, 0.317, 0.380, 0.444, 0.500, 0.650, 1.000001],
    dtype="float32",
)


def status_to_index(values) -> np.ndarray | int:
    if np.isscalar(values):
        return int(values) + STATUS_OFFSET
    arr = np.asarray(values)
    return np.clip(arr.astype(int) + STATUS_OFFSET, 0, NUM_STATUS_CODES - 1)
