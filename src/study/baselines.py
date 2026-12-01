"""Ordinary public-input Ridge and HGB; no internal validation or privileged inputs."""
import pickle
import json
import time
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from .runtime import atomic_json, sha256


def design(x, status):
    times, turbines, _ = x.shape
    # Same information as neural public x plus status/turbine embeddings.
    ids = np.tile(np.arange(turbines), times)
    status = status.reshape(-1).clip(0, 11)
    return np.concatenate([x.reshape(-1, x.shape[-1]), np.eye(turbines, dtype='float32')[ids],
                           np.eye(12, dtype='float32')[status]], axis=1)


def run_baselines(bundle, cfg, seed, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    covered = np.zeros(len(bundle.x), dtype=bool)
    for start in bundle.starts:
        covered[start:start+cfg['horizon']] = True
    # Equal eligible observations; unlike neural overlapping windows, use each row once.
    x = design(bundle.x[covered], bundle.prepared.train_pack.status_idx[covered])
    xt = design(bundle.test_x, bundle.prepared.test_pack.status_idx)
    y = bundle.y[covered].reshape(-1)
    if cfg.get('smoke'):
        index = np.arange(0, min(len(y), 2048))
        x, y = x[index], y[index]
    predictions = {}
    for name in ['ridge', 'hgb']:
        folder = directory / name
        folder.mkdir(exist_ok=True)
        marker = folder / 'complete.json'
        prediction_path = folder / 'prediction.npy'
        if marker.exists():
            saved = json.loads(marker.read_text())
            if sha256(prediction_path) != saved['prediction_sha256']:
                raise ValueError(f'Modified baseline prediction: {folder}')
            predictions[name] = np.load(prediction_path)
            continue
        if name == 'ridge':
            model = Ridge(alpha=cfg['baselines']['ridge_alpha'], solver='lsqr', tol=1e-6, max_iter=2000)
        else:
            model = HistGradientBoostingRegressor(loss='squared_error',
                max_iter=cfg['baselines']['hgb_iterations'], learning_rate=.1, max_leaf_nodes=31,
                min_samples_leaf=20, l2_regularization=0., early_stopping=False, random_state=seed, verbose=1)
        print(f'BASELINE {name} fit_rows={len(y)} features={x.shape[1]}', flush=True)
        began = time.monotonic()
        model.fit(x, y)
        print(f'BASELINE {name} fitted seconds={time.monotonic()-began:.1f}', flush=True)
        pred = model.predict(xt).reshape(bundle.prepared.test_pack.status_idx.shape) * bundle.prepared.target_scale
        if cfg['hard_status_gate']:
            pred[bundle.prepared.test_pack.status_idx != 9] = 0.
        np.save(prediction_path, pred)
        with (folder / 'model.pkl').open('wb') as f:
            pickle.dump(model, f)
        atomic_json(folder / 'config.json', {'seed': seed, 'rows': len(y), 'features': x.shape[1],
            'public_features': bundle.prepared.visible_cols, 'identity_encoding': 'turbine/status one-hot',
            'privileged_input': False, 'parameters': model.get_params(),
            'training_rows': 'unique rows covered by the same neural training windows',
            'x_scaler': {k: v.tolist() for k, v in bundle.x_scaler.items()},
            'target_scale': bundle.prepared.target_scale, 'hard_status_gate': cfg['hard_status_gate']})
        atomic_json(marker, {'prediction_sha256': sha256(prediction_path), 'model_sha256': sha256(folder / 'model.pkl')})
        predictions[name] = pred
    return predictions
