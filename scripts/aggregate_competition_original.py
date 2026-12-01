"""Aggregate completed original-protocol runs and paired experimental contrasts."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def aggregate(root):
    files = [p for p in root.glob('seed_*/WF*/metrics.csv') if (p.parent/'complete.json').exists()]
    if not files:
        return
    frame = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    # Overall is sample-weighted, computed within each seed and method.
    overall = []
    for (seed, method), group in frame.groupby(['seed', 'method']):
        if set(group.farm) != {'WF1', 'WF2'}:
            continue
        n = group.rows.sum()
        overall.append(dict(farm='Overall', seed=seed, method=method, rows=n,
                            rmse_kw=np.sqrt(np.sum(group.rows*group.rmse_kw**2)/n),
                            mae_kw=np.sum(group.rows*group.mae_kw)/n,
                            bias_kw=np.sum(group.rows*group.bias_kw)/n))
    if overall:
        frame = pd.concat([frame, pd.DataFrame(overall)], ignore_index=True)
    out = root/'aggregated'
    out.mkdir(exist_ok=True)
    frame.to_csv(out/'all_metrics.csv', index=False)
    frame.groupby(['farm', 'method']).agg(seeds=('seed', 'nunique'), rmse_mean=('rmse_kw', 'mean'),
        rmse_sd=('rmse_kw', 'std'), mae_mean=('mae_kw', 'mean'), mae_sd=('mae_kw', 'std')).to_csv(out/'summary.csv')
    pairs = []
    for (farm, seed), group in frame.groupby(['farm', 'seed']):
        lookup = group.set_index('method')
        def compare(label, reference, candidate):
            if reference not in lookup.index or candidate not in lookup.index:
                return
            pairs.append(dict(farm=farm, seed=seed, contrast=label, reference=reference, candidate=candidate,
                              rmse_gain=lookup.loc[reference, 'rmse_kw']-lookup.loc[candidate, 'rmse_kw'],
                              mae_gain=lookup.loc[reference, 'mae_kw']-lookup.loc[candidate, 'mae_kw']))
        for method in lookup.index:
            attention = method.rsplit('_', 1)[1]
            if not method.startswith('direct_'):
                compare('auxiliary_vs_direct', f'direct_no_teacher_attention_{attention}', method)
            if attention == 'on':
                compare('attention_on_vs_off', method[:-2]+'off', method)
            if 'teacher20' in method:
                compare('teacher20_vs_teacher10', method.replace('teacher20', 'teacher10'), method)
        for component in ['power_only', 'regime_only']:
            compare('full_soft_vs_component', f'{component}_teacher10_attention_on', 'soft_teacher10_attention_on')
    if pairs:
        paired = pd.DataFrame(pairs)
        paired.to_csv(out/'paired_gains.csv', index=False)
        paired.groupby(['farm', 'contrast', 'reference', 'candidate']).agg(
            seeds=('seed', 'nunique'), rmse_gain_mean=('rmse_gain', 'mean'), rmse_gain_sd=('rmse_gain', 'std'),
            mae_gain_mean=('mae_gain', 'mean'), improved_seeds=('rmse_gain', lambda x: int((x>0).sum()))).to_csv(out/'contrast_summary.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    aggregate(parser.parse_args().root)
