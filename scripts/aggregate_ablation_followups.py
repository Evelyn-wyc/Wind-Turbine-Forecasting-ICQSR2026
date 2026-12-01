"""Rescore and combine frozen follow-ups; no fitting, model selection, or calibration."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

from run_ablation import verify_reference
from run_ablation_followups import JOBS, verify_child
from run_reference import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


def comparisons(frame):
    records = []
    for (farm, seed, stage), part in frame.groupby(['farm', 'seed', 'stage']):
        scores = part.set_index(['condition', 'case'])
        def pair(name, reference, candidate):
            if reference not in scores.index or candidate not in scores.index:
                return
            left, right = scores.loc[reference], scores.loc[candidate]
            records.append(dict(farm=farm, seed=seed, stage=stage, contrast=name,
                reference=':'.join(reference), candidate=':'.join(candidate),
                rmse_gain_kw=float(left.rmse_kw-right.rmse_kw),
                mae_gain_kw=float(left.mae_kw-right.mae_kw)))
        for attention in ['off', 'on']:
            direct, kd = f'direct_attention_{attention}', f'kd_attention_{attention}'
            pair(f'kd_{attention}', ('factorial', direct), ('factorial', kd))
            pair(f'privileged_teacher_gain_{attention}', ('public-teacher', kd), ('factorial', kd))
            pair(f'public_teacher_vs_direct_{attention}', ('factorial', direct), ('public-teacher', kd))
        for method in ['direct', 'kd']:
            pair(f'attention_{method}', ('factorial', f'{method}_attention_off'), ('factorial', f'{method}_attention_on'))
            if stage == 'adapted':
                for attention in ['off', 'on']:
                    case = f'{method}_attention_{attention}'
                    pair(f'restored_vs_complete_{case}', ('complete-continuation', case), ('factorial', case))
        pair('combined_vs_direct_off', ('factorial', 'direct_attention_off'), ('factorial', 'kd_attention_on'))
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data/raw/competition')
    p.add_argument('--export-dir', type=Path)
    args = p.parse_args()
    reference, out = args.reference_run.resolve(), args.output_dir.resolve()
    cfg, _ = verify_reference(reference)
    runs = [('reference_seed42', reference)]
    available = {}
    for job in JOBS:
        path = out/job
        available[job] = path.exists() and verify_child(path, cfg, job, reference)
        if available[job]:
            runs.append((job, path))
    frames, provenance = [], []
    for name, run in runs:
        subprocess.run([sys.executable, str(ROOT/'scripts/score_ablation_test.py'),
                        '--run-dir', str(run), '--data-dir', str(args.data_dir.resolve())], check=True)
        config = json.loads((run/'resolved_config.json').read_text())
        manifest = json.loads((run/'run_manifest.json').read_text())
        table = pd.read_csv(run/'aggregated/official_test_metrics.csv')
        if not (table.seed == config['seed']).all():
            raise ValueError(f'Wrong seed labels: {run}')
        table['condition'] = config.get('control', 'factorial')
        table['run'] = name
        frames.append(table)
        provenance.append(dict(run=name, source_path=str(run), seed=config['seed'],
            condition=config.get('control', 'factorial'),
            manifest_sha256=sha256(run/'run_manifest.json'),
            scoring_sha256=sha256(run/'aggregated/official_test_scoring.json'),
            git=manifest['git']))
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated(['farm', 'seed', 'case', 'stage', 'condition']).any():
        raise ValueError('Duplicate comparison cells')
    directory = out/'aggregated'
    directory.mkdir(exist_ok=True)
    frame.to_csv(directory/'all_metrics.csv', index=False)
    factorial = frame[(frame.condition == 'factorial') & (frame.stage == 'adapted')]
    factorial.groupby(['farm', 'case']).agg(seeds=('seed', 'nunique'),
        rmse_mean_kw=('rmse_kw', 'mean'), rmse_sd_kw=('rmse_kw', 'std'),
        mae_mean_kw=('mae_kw', 'mean'), mae_sd_kw=('mae_kw', 'std'),
        bias_mean_kw=('bias_kw', 'mean')).to_csv(directory/'factorial_summary.csv')
    pairs = comparisons(frame)
    pairs.to_csv(directory/'paired_gains.csv', index=False)
    pairs[pairs.stage == 'adapted'].groupby(['farm', 'contrast']).agg(seeds=('seed', 'nunique'),
        rmse_gain_mean_kw=('rmse_gain_kw', 'mean'), rmse_gain_sd_kw=('rmse_gain_kw', 'std'),
        mae_gain_mean_kw=('mae_gain_kw', 'mean'),
        improved_seeds=('rmse_gain_kw', lambda x: int((x > 0).sum()))).to_csv(directory/'contrast_summary.csv')
    # These are 2x2 interactions on RMSE, not assertions of physical synergy.
    interaction = []
    for (farm, seed, stage), part in frame[frame.condition == 'factorial'].groupby(['farm', 'seed', 'stage']):
        v = part.set_index('case').rmse_kw
        interaction.append(dict(farm=farm, seed=seed, stage=stage,
            interaction_gain_kw=(v['direct_attention_on']-v['kd_attention_on'])
                                -(v['direct_attention_off']-v['kd_attention_off'])))
    pd.DataFrame(interaction).to_csv(directory/'interaction_gains.csv', index=False)
    write_json(directory/'coverage.json', dict(main_complete=all(available[j] for j in JOBS[:3]),
        teacher_complete=available[JOBS[3]], jobs=available, expected_factorial_seeds=[17, 29, 42],
        observed_factorial_seeds=sorted(map(int, factorial.seed.unique())), smoke=cfg['smoke']))
    write_json(directory/'provenance.json', dict(runs=provenance, analysis_script_sha256=sha256(Path(__file__)),
        primary_stage='adapted', tests='previously inspected official tests; exploratory',
        note='Controls currently use seed 42; complete-continuation starts from KD/Direct averaged weights, not from scratch.'))
    if args.export_dir:
        export = args.export_dir.resolve()
        if export.exists():
            raise FileExistsError(export)
        export.mkdir(parents=True)
        shutil.copytree(directory, export/'aggregated')
        shutil.copy2(out/'followup_plan.json', export/'followup_plan.json')
        for name, run in runs:
            target = export/'runs'/name
            target.mkdir(parents=True)
            for file in ['run_manifest.json', 'resolved_config.json', 'environment.json']:
                shutil.copy2(run/file, target/file)
        print(f'Exported summaries and provenance: {export}; full run directories need separate backup.')
    print(f'AGGREGATED {directory}', flush=True)


if __name__ == '__main__':
    main()
