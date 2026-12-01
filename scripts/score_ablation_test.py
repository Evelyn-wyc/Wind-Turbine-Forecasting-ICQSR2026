"""Score a completed official-test factorial, with labels used only in this process."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.competition_data import read_and_verify_test_truth, TARGET, TIME
from run_reference import sha256, write_json


def checked_predictions(path, test):
    prediction = pd.read_csv(path)
    if prediction.columns.tolist() != test.columns.tolist() or len(prediction) != len(test):
        raise ValueError(f'Prediction schema or row count differs: {path}')
    for column in test.columns:
        if column == TARGET:
            continue
        if column == TIME:
            same = np.array_equal(pd.to_datetime(prediction[column]), pd.to_datetime(test[column]))
        else:
            same = np.allclose(prediction[column].to_numpy(float), test[column].to_numpy(float),
                               rtol=0, atol=1e-12, equal_nan=True)
        if not same:
            raise ValueError(f'Prediction inputs/order differ in {column}: {path}')
    values = prediction[TARGET].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite predictions: {path}')
    return values


def summarize(frame):
    """Pool squared errors by row counts; report positive gains for lower RMSE."""
    pooled = []
    if frame.duplicated(['farm', 'seed', 'case', 'stage']).any():
        raise ValueError('Duplicate official metric cell')
    for (seed, case, stage), part in frame.groupby(['seed', 'case', 'stage']):
        if set(part.farm) != {'WF1', 'WF2'}:
            continue
        weights = part.rows.to_numpy(float)
        pooled.append(dict(farm='pooled', case=case, stage=stage, seed=seed,
            rows=int(weights.sum()),
            rmse_kw=float(np.sqrt(np.average(part.rmse_kw**2, weights=weights))),
            mae_kw=float(np.average(part.mae_kw, weights=weights)),
            bias_kw=float(np.average(part.bias_kw, weights=weights))))
    combined = pd.concat([frame, pd.DataFrame(pooled)], ignore_index=True)
    contrasts = []
    for (farm, seed, stage), part in combined.groupby(['farm', 'seed', 'stage']):
        score = part.set_index('case').rmse_kw
        if not {'direct_attention_off', 'direct_attention_on', 'kd_attention_off', 'kd_attention_on'} <= set(score.index):
            continue
        without = score['direct_attention_off'] - score['kd_attention_off']
        with_attention = score['direct_attention_on'] - score['kd_attention_on']
        contrasts.append(dict(farm=farm, seed=seed, stage=stage,
            kd_gain_without_attention_kw=without,
            kd_gain_with_attention_kw=with_attention,
            attention_gain_direct_kw=score['direct_attention_off'] - score['direct_attention_on'],
            attention_gain_kd_kw=score['kd_attention_off'] - score['kd_attention_on'],
            kd_attention_interaction_kw=with_attention-without))
    return combined, pd.DataFrame(contrasts, columns=['farm', 'seed', 'stage',
        'kd_gain_without_attention_kw', 'kd_gain_with_attention_kw',
        'attention_gain_direct_kw', 'attention_gain_kd_kw', 'kd_attention_interaction_kw'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/raw/competition')
    parser.add_argument('--truth-dir', type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    manifest = json.loads((run / 'run_manifest.json').read_text())
    if manifest['protocol'] != 'official_test_two_stage_factorial' or manifest['status'] != 'complete':
        raise ValueError('Scoring requires a completed official-test factorial')
    cfg = json.loads((run / 'resolved_config.json').read_text())
    if sha256(run / 'resolved_config.json') != manifest['config_sha256']:
        raise ValueError('Saved configuration changed')
    for name, digest in manifest['source_sha256'].items():
        if sha256(run / 'source' / name) != digest:
            raise ValueError(f'Source snapshot changed: {name}')
    for name, digest in manifest['artifacts_sha256'].items():
        if sha256(run / name) != digest:
            raise ValueError(f'Training artifact changed: {name}')
    truth_dir = args.truth_dir or args.data_dir
    expected = json.loads((ROOT / 'data/manifest.json').read_text())['files']
    rows, data_hashes = [], {}
    for farm in cfg['farms']:
        test_path = args.data_dir / f'{farm}_test.csv'
        truth_path = truth_dir / f'ICQSR2026_{farm}_test.xlsx'
        for path in [test_path, truth_path]:
            digest = sha256(path)
            if digest != expected[path.name]['sha256']:
                raise ValueError(f'Official evaluation file changed: {path}')
            data_hashes[path.name] = digest
        if data_hashes[test_path.name] != manifest['data'][test_path.name]['sha256']:
            raise ValueError('Test inputs differ from the training run')
        test = pd.read_csv(test_path)
        test[TIME] = pd.to_datetime(test[TIME])
        truth = read_and_verify_test_truth(truth_path, test).astype(float)
        for case in cfg['cases']:
            directory = run / 'results' / farm / 'fold_official_test' / case
            for stage in cfg.get('prediction_stages', ['average', 'adapted']):
                prediction = checked_predictions(directory / f'{stage}_predictions.csv', test)
                error = prediction - truth
                rows.append(dict(farm=farm, case=case, stage=stage, seed=cfg['seed'], rows=len(error),
                    rmse_kw=float(np.sqrt(np.mean(error**2))), mae_kw=float(abs(error).mean()),
                    bias_kw=float(error.mean())))
    frame, contrasts = summarize(pd.DataFrame(rows))
    if len(rows) != len(cfg['farms'])*len(cfg['cases'])*2:
        raise ValueError('Incomplete official prediction coverage')
    out = run / 'aggregated'
    frame.to_csv(out / 'official_test_metrics.csv', index=False)
    primary = frame[frame.stage == 'adapted'].copy()
    primary.to_csv(out / 'official_test_summary.csv', index=False)
    contrasts.to_csv(out / 'official_test_contrasts.csv', index=False)
    write_json(out / 'official_test_scoring.json', dict(success=True, smoke=cfg['smoke'],
        seed=cfg['seed'], control=cfg.get('control', 'factorial'),
        primary_stage='adapted', data_sha256=data_hashes, scored_predictions=len(rows),
        scoring_script_sha256=sha256(Path(__file__)),
        interpretation='Exploratory comparison on the previously inspected official test'))
    print(primary.to_string(index=False))
    print(f'SCORED {out}', flush=True)


if __name__ == '__main__':
    main()
