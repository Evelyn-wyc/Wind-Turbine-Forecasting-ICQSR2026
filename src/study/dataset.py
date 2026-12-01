"""Train-only normalization, public deployment tensors and three privileged channels."""
from argparse import Namespace
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .config import FARMS
from .data import prepare_farm_data, contiguous_segments, window_starts_from_segments


def normalization(x, starts, horizon, valid=None):
    # Window-multiplicity weighting, with float64 moment accumulation in chunks.
    counts = np.zeros(x.shape[0], dtype=np.float64)
    for start in starts:
        counts[start:start+horizon] += 1
    sums = np.zeros(x.shape[-1], dtype=np.float64)
    squared = np.zeros_like(sums)
    denominator = np.zeros_like(sums)
    for begin in range(0, len(x), 1024):
        a = x[begin:begin+1024].astype(np.float64)
        mask = np.isfinite(a) if valid is None else valid[begin:begin+1024]
        weight = counts[begin:begin+1024, None, None] * mask
        a = np.where(mask, a, 0.)
        sums += (a * weight).sum(axis=(0, 1))
        squared += (a * a * weight).sum(axis=(0, 1))
        denominator += weight.sum(axis=(0, 1))
    if (denominator == 0).any():
        raise ValueError('Feature has no finite training observations')
    mean = sums / denominator
    std = np.sqrt(np.maximum(squared / denominator - mean * mean, 0.))
    std[std < 1e-6] = 1.
    return {'mean': mean.astype('float32'), 'std': std.astype('float32')}


def scale(x, scaler):
    return ((x - scaler['mean']) / scaler['std']).astype('float32')


@dataclass
class Bundle:
    prepared: object
    x: np.ndarray
    test_x: np.ndarray
    z: np.ndarray
    z_valid: np.ndarray
    y: np.ndarray
    starts: list
    x_scaler: dict
    z_scaler: dict


def prepare(data_dir, farm, cfg, smoke=False):
    args = Namespace(data_dir=str(data_dir), privileged_features=cfg['privileged_features'])
    p = prepare_farm_data(farm, FARMS[farm], args)
    starts = window_starts_from_segments(contiguous_segments(p.train_pack.times), cfg['horizon'], cfg['stride'])
    if smoke:
        starts = starts[:2]
    if not starts:
        raise ValueError('No complete training windows')
    indices = p.train_pack.row_lookup['_row'].to_numpy()
    z = p.train_df.iloc[indices][cfg['privileged_features']].apply(pd.to_numeric, errors='coerce').to_numpy('float32')
    z = z.reshape(len(p.train_pack.times), len(p.turbines), 3)
    valid = np.isfinite(z)
    zs = normalization(z, starts, cfg['horizon'], valid)
    xs = normalization(p.train_pack.x_visible, starts, cfg['horizon'])
    z = np.where(valid, scale(z, zs), 0.).astype('float32')
    x = scale(p.train_pack.x_visible, xs)
    test_x = scale(p.test_pack.x_visible, xs)
    if not all(np.isfinite(a).all() for a in [x, test_x, z]):
        raise ValueError('Nonfinite normalized input')
    return Bundle(p, x, test_x, z, valid, p.train_pack.y / p.target_scale, starts, xs, zs)


class Windows(Dataset):
    def __init__(self, bundle, horizon, privileged):
        self.b = bundle
        self.horizon = horizon
        self.privileged = privileged

    def __len__(self):
        return len(self.b.starts)

    def __getitem__(self, index):
        start = self.b.starts[index]
        s = slice(start, start + self.horizon)
        b = self.b
        sample = {'x': b.x[s], 'y': b.y[s].astype('float32'),
                  'status': b.prepared.train_pack.status_idx[s].astype('int64'),
                  'wind': b.prepared.train_pack.wind_raw[s]}
        if self.privileged:
            sample.update(z=b.z[s], z_valid=b.z_valid[s])
        return {k: torch.from_numpy(v) for k, v in sample.items()}


def teacher_input(batch, source):
    if source == 'public':
        z = batch['x'].new_zeros((*batch['x'].shape[:-1], 3))
    elif source == 'privileged':
        z = batch['z']
    else:
        raise ValueError(source)
    return torch.cat([batch['x'], z], dim=-1)
