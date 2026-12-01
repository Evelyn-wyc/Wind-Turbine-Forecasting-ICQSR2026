"""Run the remaining paper controls, reusing the completed three-seed factorial.

Stages: check, teacher, interval, averaging, all, score. Training streams logs and
resumes epoch checkpoints. Scoring is separate and is the only stage reading truth.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_ablation import verify_reference, verify_inputs, check_reference_implementation
from run_ablation_followups import stream, verify_child
from run_reference import capture, sha256, write_json
from run_study import environment

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 29, 42)


def jobs():
    return [dict(name=f'shared_teacher_seed{s}', seed=s, stage='teacher', control='public-teacher')
            for s in (17, 29)] + [
        dict(name=f'direct_interval_seed{s}', seed=s, stage='interval', control='direct-interval')
        for s in SEEDS] + [dict(name='epoch20_continuation_seed42', seed=42,
                               stage='averaging', control='epoch20-continuation')]


def verify_child_run(run, reference_cfg, reference, job):
    manifest = json.loads((run/'run_manifest.json').read_text())
    cfg = json.loads((run/'resolved_config.json').read_text())
    if manifest['protocol'] != 'official_test_two_stage_factorial':
        raise ValueError(f'Unexpected child protocol: {run}')
    expected = dict(reference_cfg, control=job['control'])
    if job['control'] == 'public-teacher':
        expected.update(cases=['kd_attention_off','kd_attention_on'],
                        teacher_inputs='public_channels_in_full_width_with_zero_privileged_channels')
    elif job['control'] == 'direct-interval':
        expected.update(cases=['direct_interval_attention_off','direct_interval_attention_on'],
            interval_supervision_weight=reference_cfg['regime_weight'], teacher_inputs='none', teacher_attention=False)
    else:
        expected.update(prediction_stages=['epoch20','adapted'], continuation_start='saved_base_epoch20_weights')
    if cfg != expected or cfg['seed'] != job['seed']:
        raise ValueError(f'Child configuration does not match the planned control: {run}')
    if sha256(run/'resolved_config.json') != manifest['config_sha256']:
        raise ValueError(f'Child configuration hash changed: {run}')
    if sha256(reference/'run_manifest.json') != manifest['reference']['manifest_sha256']:
        raise ValueError(f'Child references a different experiment: {run}')
    for base, entries in [(run/'source', manifest['source_sha256']),
                           (run, manifest.get('artifacts_sha256', {}))]:
        for name, digest in entries.items():
            if sha256(base/name) != digest:
                raise ValueError(f'Child artifact changed: {base/name}')
    return manifest['status'] == 'complete'


def controls_comparisons(frame):
    from aggregate_ablation_followups import comparisons
    import pandas as pd
    if frame.duplicated(['farm','seed','stage','condition','case']).any():
        raise ValueError('Duplicate paper comparison cells')
    old = comparisons(frame)
    rows = []
    for (farm, seed, stage), part in frame.groupby(['farm','seed','stage']):
        scores = part.set_index(['condition','case'])
        def pair(name, reference, candidate):
            if reference not in scores.index or candidate not in scores.index:
                return
            left, right = scores.loc[reference], scores.loc[candidate]
            rows.append(dict(farm=farm, seed=int(seed), stage=stage, contrast=name,
                reference=':'.join(reference), candidate=':'.join(candidate),
                rmse_gain_kw=float(left.rmse_kw-right.rmse_kw),
                mae_gain_kw=float(left.mae_kw-right.mae_kw)))
        for att in ['off','on']:
            interval = ('direct-interval', f'direct_interval_attention_{att}')
            pair(f'interval_supervision_gain_{att}', ('factorial',f'direct_attention_{att}'), interval)
            pair(f'kd_vs_direct_interval_{att}', interval, ('factorial',f'kd_attention_{att}'))
            pair(f'shared_teacher_vs_direct_interval_{att}', interval, ('public-teacher',f'kd_attention_{att}'))
        if stage == 'adapted':
            for case in ['direct_attention_off','direct_attention_on','kd_attention_off','kd_attention_on']:
                pair(f'tail_average_gain_{case}', ('epoch20-continuation',case), ('factorial',case))
    return pd.concat([old, pd.DataFrame(rows)], ignore_index=True)


def score(out, references, shared42, data_dir, export_dir):
    import pandas as pd
    runs = [(f'factorial_seed{s}', references[s]) for s in SEEDS]
    runs += [('shared_teacher_seed42', shared42)] + [(j['name'], out/j['name']) for j in jobs()]
    frames, provenance = [], []
    for name, run in runs:
        subprocess.run([sys.executable, str(ROOT/'scripts/score_ablation_test.py'),
                        '--run-dir', str(run), '--data-dir', str(data_dir)], check=True)
        cfg = json.loads((run/'resolved_config.json').read_text())
        frame = pd.read_csv(run/'aggregated/official_test_metrics.csv')
        frame['condition'], frame['run'] = cfg.get('control','factorial'), name
        frames.append(frame)
        provenance.append(dict(name=name, path=str(run), seed=cfg['seed'],
            condition=cfg.get('control','factorial'), manifest_sha256=sha256(run/'run_manifest.json'),
            scoring_sha256=sha256(run/'aggregated/official_test_scoring.json')))
    all_metrics = pd.concat(frames, ignore_index=True)
    pairs = controls_comparisons(all_metrics)
    directory = out/'aggregated'
    directory.mkdir(exist_ok=True)
    all_metrics.to_csv(directory/'all_metrics.csv', index=False)
    primary = all_metrics[all_metrics.stage == 'adapted']
    primary.groupby(['farm','condition','case']).agg(seeds=('seed','nunique'),
        rmse_mean_kw=('rmse_kw','mean'), rmse_sd_kw=('rmse_kw','std'),
        mae_mean_kw=('mae_kw','mean'), mae_sd_kw=('mae_kw','std')).to_csv(directory/'summary.csv')
    pairs.to_csv(directory/'paired_gains.csv', index=False)
    pairs[pairs.stage == 'adapted'].groupby(['farm','contrast']).agg(seeds=('seed','nunique'),
        rmse_gain_mean_kw=('rmse_gain_kw','mean'), rmse_gain_sd_kw=('rmse_gain_kw','std'),
        improved_seeds=('rmse_gain_kw',lambda v: int((v>0).sum())),
        mae_gain_mean_kw=('mae_gain_kw','mean')).to_csv(directory/'contrast_summary.csv')
    write_json(directory/'coverage.json', dict(complete=True, seeds=list(SEEDS),
        averaging_seeds=[42], primary_stage='adapted', metric_rows=len(all_metrics),
        runs=provenance, scored_with=sha256(Path(__file__)),
        interpretation='Exploratory results on previously inspected official tests'))
    if export_dir:
        export_dir.mkdir(parents=True, exist_ok=False)
        shutil.copytree(directory, export_dir/'aggregated')
        shutil.copy2(out/'paper_controls_plan.json', export_dir/'paper_controls_plan.json')
        for name, run in runs:
            target = export_dir/'runs'/name
            target.mkdir(parents=True)
            for file in ['run_manifest.json','resolved_config.json','environment.json']:
                shutil.copy2(run/file, target/file)
        print(f'EXPORTED small summaries: {export_dir}; keep full outputs separately', flush=True)
    print(f'SCORED {directory}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['check','teacher','interval','averaging','all','score'], default='all')
    parser.add_argument('--reference-run', type=Path, default=ROOT/'outputs/official_test_ablation_seed42')
    parser.add_argument('--followups-dir', type=Path, default=ROOT/'outputs/official_test_followups')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/paper_controls_gpu')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data/raw/competition')
    parser.add_argument('--export-dir', type=Path)
    args = parser.parse_args()
    if args.export_dir and args.stage != 'score':
        parser.error('--export-dir belongs to --stage score')
    out, data = args.output_dir.resolve(), args.data_dir.resolve()
    references = {42: args.reference_run.resolve(),
                  17: args.followups_dir.resolve()/'seed_17', 29: args.followups_dir.resolve()/'seed_29'}
    shared42 = args.followups_dir.resolve()/'public_teacher_seed42'
    configs, manifests = {}, {}
    for seed, run in references.items():
        print(f'CHECK reference seed={seed}: {run}', flush=True)
        try:
            cfg, manifest = verify_reference(run)
        except (OSError,ValueError) as error:
            raise RuntimeError(f'Reference verification failed: {run}. Keep/restore the original '
                               'complete server directory, including base/last.pt and teacher/last.pt.') from error
        if cfg['seed'] != seed or set(cfg['farms']) != {'WF1','WF2'}:
            raise ValueError(f'Wrong seed/farms in {run}')
        if verify_inputs(data,cfg['farms']) != manifest['data']:
            raise ValueError('Different raw data')
        configs[seed], manifests[seed] = cfg, manifest
    common = {k:v for k,v in configs[42].items() if k != 'seed'}
    if any({k:v for k,v in configs[s].items() if k != 'seed'} != common for s in SEEDS):
        raise ValueError('The three main runs must have the same protocol apart from seed')
    if not verify_child(shared42, configs[42], 'public_teacher_seed42', references[42]):
        raise ValueError('The existing shared-input teacher seed42 run must be complete')
    if out in [*references.values(), shared42] or any(r in out.parents or out in r.parents
                                                    for r in [*references.values(), shared42]):
        raise ValueError('Use a separate output directory for paper controls')
    identity = dict(protocol='paper_information_and_training_controls', jobs=jobs(),
        reference_manifest_sha256={str(s):sha256(r/'run_manifest.json') for s,r in references.items()},
        shared_teacher42_manifest_sha256=sha256(shared42/'run_manifest.json'),
        main_seeds=list(SEEDS), averaging_seeds=[42], truth_used_in_training=False,
        smoke=configs[42]['smoke'])
    selected = jobs() if args.stage == 'all' else [j for j in jobs() if j['stage'] == args.stage]
    if args.stage not in ['score']:
        for run in references.values():
            check_reference_implementation(run)
        current = environment(configs[42])['critical']
        for run in references.values():
            if current != json.loads((run/'environment.json').read_text())['critical']:
                raise ValueError('Use the same device/package environment as the reused server runs')
    if out.exists():
        if json.loads((out/'paper_controls_plan.json').read_text())['identity'] != identity:
            raise ValueError('Output directory belongs to another control plan/reference')
        plan = json.loads((out/'paper_controls_plan.json').read_text())
        for name, digest in plan['source_sha256'].items():
            if sha256(out/'source'/name) != digest:
                raise ValueError(f'Suite source snapshot changed: {name}')
    elif args.stage == 'score':
        raise FileNotFoundError('Run the paper controls before scoring')
    if args.stage == 'check':
        print('PREFLIGHT PASSED. Plan: 4 new Teachers, 20 two-stage deployment models, '
              '8 short continuations; 6 jobs. No model fitted.', flush=True)
        return
    if args.stage == 'score':
        for job in jobs():
            if not verify_child_run(out/job['name'], configs[job['seed']], references[job['seed']], job):
                raise ValueError(f'Unfinished job: {job["name"]}')
        score(out, references, shared42, data, args.export_dir.resolve() if args.export_dir else None)
        return
    if not out.exists():
        status, revision = capture(['git','status','--porcelain']), capture(['git','rev-parse','HEAD'])
        if not configs[42]['smoke'] and (status.get('returncode') != 0 or status['stdout'].strip()):
            raise RuntimeError('Commit changes and use a clean worktree for formal training')
        out.mkdir(parents=True, exist_ok=False)
        snapshot = out/'source'
        snapshot.mkdir()
        for name in ['scripts','src','configs']:
            shutil.copytree(ROOT/name, snapshot/name, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        (snapshot/'data').mkdir()
        shutil.copy2(ROOT/'data/manifest.json', snapshot/'data/manifest.json')
        write_json(out/'paper_controls_plan.json', dict(identity=identity, git=revision,
            created_utc=datetime.now(timezone.utc).isoformat(),
            source_sha256={str(p.relative_to(snapshot)):sha256(p) for p in snapshot.rglob('*') if p.is_file()}))
    with (out/'run.log').open('a', encoding='utf-8') as log:
        for job in selected:
            run, reference = out/job['name'], references[job['seed']]
            complete = run.exists() and verify_child_run(run, configs[job['seed']], reference, job)
            if complete:
                message = f'SKIP completed {job["name"]}\n'
                print(message, end='', flush=True)
                log.write(message); log.flush()
                continue
            command = [sys.executable, str(out/'source/scripts/run_ablation.py'),
                       '--data-dir', str(data), '--reference-run', str(reference)]
            if run.exists():
                command += ['--resume', str(run)]
            else:
                command += ['--control',job['control'],'--output-dir',str(run)]
                if configs[job['seed']]['smoke']:
                    command += ['--smoke']
            stream(command,log)
            if not verify_child_run(run,configs[job['seed']],reference,job):
                raise RuntimeError(f'Incomplete child: {job["name"]}')
    print(f'COMPLETE stage={args.stage}; log={out/"run.log"}. Score with --stage score.', flush=True)


if __name__ == '__main__':
    main()
