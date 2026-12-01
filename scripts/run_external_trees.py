"""Independent, single-seed full-data tree benchmarks; never tune on test labels."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS', '6')
import numpy as np
import pandas as pd
import sklearn
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from src.study.features import engineer_features, TIME_COL, TURBINE_COL, TARGET_COL, STATUS_COL
from src.competition_data import read_and_verify_test_truth


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def score(pred, truth):
    error = np.asarray(pred, float) - np.asarray(truth, float)
    assert np.isfinite(error).all()
    return dict(rows=len(error), rmse_kw=float(np.sqrt(np.mean(error**2))),
                mae_kw=float(np.mean(abs(error))), bias_kw=float(np.mean(error)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='outputs/external_benchmarks_cpu_20261115/trees')
    p.add_argument('--methods', nargs='+', default=['lightgbm', 'hist_gradient_boosting', 'random_forest', 'extra_trees'])
    p.add_argument('--threads', type=int, default=6)
    args = p.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    own_hash = sha(__file__)
    protocol = dict(seed=42, source_sha256=own_hash, sklearn=sklearn.__version__,
                    lightgbm=lgb.__version__, threads=args.threads,
                    selection='fixed configurations; all finite training labels; no test-based selection',
                    inputs='engineered shared covariates, turbine and status indicators',
                    postprocessing='set predictions to zero when supplied status is not 8')
    if (out / 'protocol.json').exists():
        previous = json.loads((out / 'protocol.json').read_text())
        assert {k:v for k,v in previous.items() if k != 'source_sha256'} == {
            k:v for k,v in protocol.items() if k != 'source_sha256'}
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    (out / f'source_{own_hash[:12]}.py').write_bytes(Path(__file__).read_bytes())
    models = dict(
        lightgbm=lambda: lgb.LGBMRegressor(n_estimators=500, learning_rate=.05, num_leaves=31,
            min_child_samples=100, reg_lambda=1., random_state=42, n_jobs=args.threads,
            deterministic=True, force_col_wise=True, verbosity=-1),
        hist_gradient_boosting=lambda: HistGradientBoostingRegressor(max_iter=300,
            learning_rate=.1, max_leaf_nodes=31, min_samples_leaf=20,
            early_stopping=False, random_state=42),
        random_forest=lambda: RandomForestRegressor(n_estimators=100, n_jobs=args.threads,
            random_state=42, max_leaf_nodes=32768),
        extra_trees=lambda: ExtraTreesRegressor(n_estimators=100, n_jobs=args.threads,
            random_state=42, max_leaf_nodes=32768))
    rows = []
    for farm in ['WF1', 'WF2']:
        raw = ROOT / 'data/raw/competition'
        train = pd.read_csv(raw / f'{farm}_train.csv', parse_dates=[TIME_COL])
        test = pd.read_csv(raw / f'{farm}_test.csv', parse_dates=[TIME_COL])
        columns = [c for c in test if c in train and c not in [TIME_COL, TURBINE_COL, TARGET_COL]]
        x, feature_names = engineer_features(train, columns)
        xt, _ = engineer_features(test, columns, expected_cols=feature_names)
        # Identical numeric designs for all four tree estimators.
        for col in [TURBINE_COL, STATUS_COL]:
            levels = sorted(train[col].dropna().unique())
            for k, value in enumerate(levels):
                x[f'{col}_{k}'] = (train[col].to_numpy() == value).astype('float32')
                xt[f'{col}_{k}'] = (test[col].to_numpy() == value).astype('float32')
        x.columns = xt.columns = [f'f{i}' for i in range(len(x.columns))]
        y = train[TARGET_COL].to_numpy(float)
        valid = np.isfinite(y)
        x = x.loc[valid].to_numpy('float32'); xt = xt.to_numpy('float32'); y = y[valid]
        manifest = dict(shared_columns=columns, engineered_features=feature_names,
                        training_rows=len(y), features=x.shape[1],
                        hashes={f'{farm}_{part}.csv': sha(raw/f'{farm}_{part}.csv') for part in ['train','test']})
        (out / f'{farm}_data.json').write_text(json.dumps(manifest, indent=2))
        for method in args.methods:
            folder = out / f'{farm}_{method}'
            folder.mkdir(exist_ok=True)
            if not (folder / 'complete.json').exists():
                model = models[method]()
                (folder / 'parameters.json').write_text(json.dumps(model.get_params(), indent=2))
                print(f'FIT {farm} {method} rows={len(y)} features={x.shape[1]}', flush=True)
                began = time.monotonic()
                with threadpool_limits(limits=args.threads):
                    model.fit(x, y)
                    fit_seconds = time.monotonic() - began
                    model.predict(xt[:100])
                    began = time.monotonic()
                    prediction = model.predict(xt)
                    predict_seconds = time.monotonic() - began
                prediction[test[STATUS_COL].to_numpy() != 8] = 0.
                np.save(folder / 'prediction.npy', prediction)
                with (folder / 'model.pkl').open('wb') as f:
                    pickle.dump(model, f, protocol=5)
                # Test truth is opened only after the fitted predictions have been saved.
                truth = read_and_verify_test_truth(raw / f'ICQSR2026_{farm}_test.xlsx', test)
                result = dict(farm=farm, method=method, seed=42, **score(prediction, truth),
                              source_sha256=own_hash,
                              fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                              model_bytes=(folder/'model.pkl').stat().st_size,
                              prediction_sha256=sha(folder/'prediction.npy'))
                (folder / 'complete.json').write_text(json.dumps(result, indent=2))
                print(result, flush=True)
            rows.append(json.loads((folder / 'complete.json').read_text()))
            pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    for method in args.methods:
        cells = [r for r in rows if r['method'] == method]
        n = sum(r['rows'] for r in cells)
        rows.append(dict(farm='pooled', method=method, seed=42, rows=n,
            rmse_kw=np.sqrt(sum(r['rows']*r['rmse_kw']**2 for r in cells)/n),
            mae_kw=sum(r['rows']*r['mae_kw'] for r in cells)/n,
            fit_seconds=sum(r['fit_seconds'] for r in cells),
            predict_seconds=sum(r['predict_seconds'] for r in cells),
            model_bytes=sum(r['model_bytes'] for r in cells)))
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    (out / 'complete.json').write_text(json.dumps(dict(success=True, fits=len(rows)-len(args.methods)), indent=2))


if __name__ == '__main__':
    main()
