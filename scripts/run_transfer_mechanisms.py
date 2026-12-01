"""Frozen, resumable teacher-source/literature-loss controls; scoring is separate."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_ablation import verify_inputs
from run_reference import capture
from run_study import environment
from src.study.runtime import atomic_json, sha256


def selected_cases(plan, suite):
    return [c for c in plan['cases'] if suite == 'all' or c['suite'] == suite]


def verify_snapshot(run):
    manifest = json.loads((run/'run_manifest.json').read_text())
    if manifest['protocol'] != 'controlled_teacher_sources_and_transfer_losses':
        raise ValueError('Output directory belongs to another protocol')
    if sha256(run/'resolved_config.json') != manifest['config_sha256']:
        raise ValueError('Saved configuration changed')
    for name, digest in manifest['source_sha256'].items():
        if sha256(run/'source'/name) != digest:
            raise ValueError(f'Source snapshot changed: {name}')
    return manifest


def verify_results(run, plan, suite):
    from transfer_mechanism_worker import verified_complete
    missing = []
    for farm in plan['farms']:
        for seed in plan['seeds']:
            root = run/'results'/farm/f'seed_{seed}'
            for case in selected_cases(plan, suite):
                if not verified_complete(root/case['name']):
                    missing.append(f'{farm}/seed_{seed}/{case["name"]}')
            sources = {c['source'] for c in selected_cases(plan, suite) if c['source']}
            for source in sources:
                if not verified_complete(root/'teachers'/source):
                    missing.append(f'{farm}/seed_{seed}/teachers/{source}')
    return missing


def score(run, data, truth_dir, plan, suite, export):
    # Import the label reader only in this post-training branch.
    import numpy as np
    import pandas as pd
    from src.competition_data import read_and_verify_test_truth
    from src.transfer_mechanisms import summarize_metrics
    from score_ablation_test import checked_predictions
    missing = verify_results(run, plan, suite)
    if missing:
        raise ValueError(f'Finish the selected suite before scoring: {missing}')
    rows, provenance = [], {}
    expected = json.loads((ROOT/'data/manifest.json').read_text())['files']
    for farm in plan['farms']:
        test = pd.read_csv(data/f'{farm}_test.csv', parse_dates=['Time'])
        truth_path = truth_dir/f'ICQSR2026_{farm}_test.xlsx'
        if sha256(truth_path) != expected[truth_path.name]['sha256']:
            raise ValueError(f'Truth workbook hash differs: {truth_path}')
        truth = read_and_verify_test_truth(truth_path, test).astype(float)
        provenance[truth_path.name] = sha256(truth_path)
        for seed in plan['seeds']:
            for case in selected_cases(plan, suite):
                location = run/'results'/farm/f'seed_{seed}'/case['name']
                for stage in plan['prediction_stages']:
                    path = location/f'{stage}_predictions.csv'
                    error = checked_predictions(path, test) - truth
                    rows.append(dict(farm=farm, seed=seed, case=case['name'], stage=stage,
                        rows=len(error), rmse_kw=float(np.sqrt(np.mean(error**2))),
                        mae_kw=float(abs(error).mean()), bias_kw=float(error.mean())))
                    provenance[str(path.relative_to(run))] = sha256(path)
    frame, pairs = summarize_metrics(pd.DataFrame(rows), plan)
    output = run/'aggregated'/suite
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output/'metrics.csv', index=False)
    pairs.to_csv(output/'paired_gains.csv', index=False)
    frame[frame.stage == plan['primary_stage']].groupby(['farm','case']).agg(
        seeds=('seed','nunique'), rmse_mean_kw=('rmse_kw','mean'), rmse_sd_kw=('rmse_kw','std'),
        mae_mean_kw=('mae_kw','mean'), mae_sd_kw=('mae_kw','std')).to_csv(output/'summary.csv')
    pairs[pairs.stage == plan['primary_stage']].groupby(['farm','contrast']).agg(
        seeds=('seed','nunique'), rmse_gain_mean_kw=('rmse_gain_kw','mean'),
        rmse_gain_sd_kw=('rmse_gain_kw','std'), improved_seeds=('rmse_gain_kw',lambda v:int((v>0).sum())),
        mae_gain_mean_kw=('mae_gain_kw','mean')).to_csv(output/'contrast_summary.csv')
    atomic_json(output/'coverage.json', dict(complete=True, suite=suite, seeds=plan['seeds'],
        farms=plan['farms'], cases=[c['name'] for c in selected_cases(plan,suite)],
        primary_stage=plan['primary_stage'], smoke=plan['smoke'],
        evaluation='Previously inspected official test; exploratory, not a fresh blind test',
        source_sha256=provenance, run_manifest_sha256=sha256(run/'run_manifest.json')))
    atomic_json(output/'scorer.json', dict(
        source_sha256={name:sha256(ROOT/name) for name in ['scripts/run_transfer_mechanisms.py',
            'scripts/score_ablation_test.py','src/competition_data.py','src/transfer_mechanisms.py']},
        python=sys.version, numpy=np.__version__, pandas=pd.__version__))
    if export:
        export.mkdir(parents=True, exist_ok=False)
        shutil.copytree(output, export/'aggregated')
        for name in ['resolved_config.json','run_manifest.json','environment.json']:
            shutil.copy2(run/name, export/name)
        for path in (run/'results').rglob('*.json'):
            if path.name.endswith('_train_probes.json') or path.name == 'data_protocol.json':
                dest = export/path.relative_to(run)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        print(f'EXPORTED {export}; keep full outputs separately', flush=True)
    print(frame[frame.stage == plan['primary_stage']].to_string(index=False), flush=True)
    print(f'SCORED {output}', flush=True)


def stream(command, run, env):
    with (run/'run.log').open('a', encoding='utf-8') as log:
        header = f'COMMAND {json.dumps(command)}\n'
        print(header, end='', flush=True)
        log.write(header); log.flush()
        proc = subprocess.Popen(command, cwd=run/'source', env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line); log.flush()
            if proc.wait():
                raise RuntimeError(f'Worker failed. See {run/"run.log"}; rerun the same command to resume.')
        except BaseException:
            if proc.poll() is None:
                proc.terminate(); proc.wait()
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['check','train','score'], default='train')
    p.add_argument('--suite', choices=['core','literature','all'], default='all')
    p.add_argument('--output-dir', type=Path, default=ROOT/'outputs/transfer_mechanisms_gpu')
    p.add_argument('--data-dir', type=Path, default=ROOT/'data/raw/competition')
    p.add_argument('--truth-dir', type=Path)
    p.add_argument('--export-dir', type=Path)
    p.add_argument('--device', choices=['cpu','cuda'])
    p.add_argument('--farms', choices=['WF1','WF2'], nargs='+')
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.export_dir and args.stage != 'score':
        p.error('--export-dir belongs to scoring')
    run, data = args.output_dir.resolve(), args.data_dir.resolve()
    saved = (run/'run_manifest.json').exists()
    if saved:
        manifest = verify_snapshot(run)
        plan = json.loads((run/'resolved_config.json').read_text())
        for key in ['device','farms','seeds']:
            value = getattr(args, key)
            if value is not None and value != plan[key]:
                raise ValueError(f'Resume cannot change {key}')
        if args.smoke and not plan['smoke']:
            raise ValueError('Cannot resume a formal run as smoke')
    else:
        if args.stage == 'score':
            raise FileNotFoundError('Train this experiment before scoring')
        plan = json.loads((ROOT/'configs/transfer_mechanisms.json').read_text())
        plan.update(device=args.device or 'cuda', farms=args.farms or plan['farms'],
                    seeds=args.seeds or plan['seeds'], smoke=args.smoke)
        if args.smoke:
            plan.update(teacher_epochs=1, student_epochs=2, average_last=2,
                        adaptation_epochs=1, hidden_size=8, threads=2)
        if len(set(plan['seeds'])) != len(plan['seeds']) or len(set(plan['farms'])) != len(plan['farms']):
            raise ValueError('Duplicate farms or seeds')
    records = verify_inputs(data, plan['farms'])
    if saved and records != manifest['data']:
        raise ValueError('Training data differ from the frozen run')
    cases = selected_cases(plan, args.suite)
    cells = len(plan['seeds'])*len(plan['farms'])
    print(f'PLAN suite={args.suite}: {len(cases)*cells} deployment fits + '
          f'{len({c["source"] for c in cases if c["source"]})*cells} Teachers; '
          'shared Teachers reused across suites; no validation fits', flush=True)
    if args.stage == 'score':
        score(run, data, (args.truth_dir or data).resolve(), plan, args.suite,
              args.export_dir.resolve() if args.export_dir else None)
        return
    import torch
    if plan['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use the server icqsr environment')
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS=str(plan['threads']),
               MKL_NUM_THREADS=str(plan['threads']))
    current_environment = environment(plan)
    current_environment['worker_environment'] = {k:env[k] for k in
        ['CUBLAS_WORKSPACE_CONFIG','OMP_NUM_THREADS','MKL_NUM_THREADS']}
    if saved and current_environment['critical'] != json.loads((run/'environment.json').read_text())['critical']:
        raise ValueError('Critical environment changed; resume in the original environment')
    if args.stage == 'check':
        print('PREFLIGHT PASSED. No files or models created.', flush=True)
        return
    if not saved:
        status, revision = capture(['git','status','--porcelain']), capture(['git','rev-parse','HEAD'])
        if not plan['smoke'] and (status.get('returncode') != 0 or status['stdout'].strip()
                                  or revision.get('returncode') != 0):
            raise RuntimeError('Commit/pull source and configuration before a formal run')
        if run.exists() and any(run.iterdir()):
            raise ValueError('Use a new or empty output directory')
        run.mkdir(parents=True, exist_ok=True)
        for directory in ['src','scripts','configs']:
            shutil.copytree(ROOT/directory, run/'source'/directory,
                            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        atomic_json(run/'resolved_config.json', plan)
        atomic_json(run/'environment.json', current_environment)
        manifest = dict(protocol=plan['protocol'], status='running', data=records,
            git=revision, git_status=status, smoke=plan['smoke'],
            created_utc=datetime.now(timezone.utc).isoformat(),
            config_sha256=sha256(run/'resolved_config.json'),
            source_sha256={str(f.relative_to(run/'source')):sha256(f)
                           for f in sorted((run/'source').rglob('*')) if f.is_file()})
        atomic_json(run/'run_manifest.json', manifest)
    for farm in plan['farms']:
        for seed in plan['seeds']:
            env['PYTHONHASHSEED'] = str(seed)
            command = [sys.executable, str(run/'source/scripts/transfer_mechanism_worker.py'),
                '--run-dir',str(run),'--data-dir',str(data),'--farm',farm,'--seed',str(seed),
                '--suite',args.suite]
            stream(command, run, env)
    missing = verify_results(run, plan, 'all')
    manifest.update(status='complete' if not missing else 'partial', incomplete_cases=missing)
    atomic_json(run/'run_manifest.json', manifest)
    print(f'TRAINING {manifest["status"]}: {run}. Score in a separate step.', flush=True)


if __name__ == '__main__':
    main()
