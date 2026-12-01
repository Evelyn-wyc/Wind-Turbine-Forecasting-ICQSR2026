"""Run/resume paired KD x attention experiments and reference-checkpoint controls."""
import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from run_reference import capture, sha256, write_json
from run_study import environment

ROOT = Path(__file__).resolve().parents[1]


def verify_reference(run):
    manifest = json.loads((run / 'run_manifest.json').read_text())
    cfg = json.loads((run / 'resolved_config.json').read_text())
    if manifest['status'] != 'complete' or cfg['protocol'] != 'official_test_two_stage_factorial':
        raise ValueError('The reference must be a completed official-test factorial')
    if cfg.get('control', 'factorial') != 'factorial':
        raise ValueError('Controls must start from the original four-group factorial')
    if sha256(run / 'resolved_config.json') != manifest['config_sha256']:
        raise ValueError('Reference configuration changed')
    for root, entries in [(run / 'source', manifest['source_sha256']), (run, manifest['artifacts_sha256'])]:
        for name, digest in entries.items():
            if sha256(root / name) != digest:
                raise ValueError(f'Reference artifact changed: {name}')
    return cfg, manifest


def check_reference_implementation(reference):
    """Keep the paired training arithmetic identical to the reused seed-42 run."""
    for relative in ['src/study/model.py', 'src/study/runtime.py', 'src/study/config.py',
                     'src/masked_transfer.py', 'scripts/run_masked_adaptation.py']:
        if sha256(ROOT/relative) != sha256(reference/'source'/relative):
            raise ValueError(f'Core implementation differs from reused reference: {relative}')
    for saved in (reference/'source/src/competition_original').glob('*.py'):
        relative = saved.relative_to(reference/'source')
        if sha256(ROOT/relative) != sha256(saved):
            raise ValueError(f'Preprocessing/reference code changed: {relative}')
    def functions(path):
        return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef)}
    old = functions(reference/'source/scripts/ablation_worker.py')
    new = functions(ROOT/'scripts/ablation_worker.py')
    for name in ['prepare_partitions', 'make_model', 'fit_stage', 'evaluate', 'export_model']:
        if old[name] != new[name]:
            raise ValueError(f'Paired training/evaluation function changed: {name}')


def aggregate(run, cfg):
    import pandas as pd
    rows, contrasts = [], []
    for farm in cfg['farms']:
        for fold in cfg['selected_folds']:
            path = run / 'results' / farm / f'fold_{fold}' / 'complete.json'
            if path.exists():
                rows.extend(json.loads(path.read_text())['metrics'])
    out = run / 'aggregated'
    out.mkdir(exist_ok=True)
    if cfg['protocol'] == 'official_test_two_stage_factorial':
        if rows:
            pd.DataFrame(rows).to_csv(out / 'prediction_inventory.csv', index=False)
        expected = len(cfg['farms']) * len(cfg['cases']) * 2
        coverage = dict(complete=len(rows) == expected, expected_predictions=expected,
                        actual_predictions=len(rows), primary_stage='adapted', seed=cfg['seed'],
                        control=cfg.get('control', 'factorial'),
                        smoke=cfg['smoke'], evaluation='official_test')
        write_json(out / 'coverage.json', coverage)
        return coverage
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(out / 'metrics.csv', index=False)
        for (farm, fold, stage), part in frame.groupby(['farm', 'fold', 'stage']):
            score = part.set_index('case').rmse_kw
            if set(score.index) != set(cfg['cases']):
                raise ValueError('Incomplete factorial cell')
            kd_off = score['direct_attention_off'] - score['kd_attention_off']
            kd_on = score['direct_attention_on'] - score['kd_attention_on']
            contrasts.append(dict(farm=farm, fold=int(fold), stage=stage,
                kd_gain_without_attention_kw=kd_off, kd_gain_with_attention_kw=kd_on,
                attention_gain_direct_kw=score['direct_attention_off']-score['direct_attention_on'],
                attention_gain_kd_kw=score['kd_attention_off']-score['kd_attention_on'],
                kd_attention_interaction_kw=kd_on-kd_off))
        pd.DataFrame(contrasts).to_csv(out / 'paired_contrasts.csv', index=False)
        primary = frame[frame.stage == 'adapted']
        summary = primary.groupby(['farm', 'case'], as_index=False).agg(
            mean_window_rmse_kw=('rmse_kw', 'mean'), mean_window_mae_kw=('mae_kw', 'mean'),
            windows=('fold', 'nunique'))
        summary.to_csv(out / 'historical_summary.csv', index=False)
    expected = len(cfg['farms']) * len(cfg['selected_folds']) * len(cfg['cases']) * 2
    coverage = dict(complete=len(rows) == expected, expected_scores=expected, actual_scores=len(rows),
                    primary_stage='adapted', seed=cfg['seed'], smoke=cfg['smoke'])
    write_json(out / 'coverage.json', coverage)
    return coverage


def verify_inputs(data_dir, farms):
    expected = json.loads((ROOT / 'data/manifest.json').read_text())['files']
    records = {}
    for farm in farms:
        for suffix in ['train', 'test']:
            name = f'{farm}_{suffix}.csv'
            path = data_dir / name
            if not path.is_file() or sha256(path) != expected[name]['sha256']:
                raise ValueError(f'Missing or mismatched raw CSV: {path}')
            records[name] = expected[name]
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--evaluation', choices=['historical', 'official-test'])
    parser.add_argument('--folds', type=int, nargs='+', choices=[0, 1, 2])
    parser.add_argument('--farms', nargs='+', choices=['WF1', 'WF2'])
    parser.add_argument('--threads', type=int)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--control', choices=['complete-continuation', 'public-teacher',
                                             'direct-interval', 'epoch20-continuation'])
    parser.add_argument('--reference-run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.resume:
        if any(v is not None for v in [args.device,args.seed,args.evaluation,args.folds,args.farms,args.threads,args.output_dir,args.control]) or args.smoke:
            parser.error('--resume uses the saved protocol; only data/reference paths may relocate')
        run = args.resume.resolve()
        manifest = json.loads((run / 'run_manifest.json').read_text())
        if manifest['protocol'] not in ['historical_two_stage_factorial', 'official_test_two_stage_factorial']:
            raise ValueError('Not a two-stage ablation run')
        cfg = json.loads((run / 'resolved_config.json').read_text())
        if sha256(run / 'resolved_config.json') != manifest['config_sha256']:
            raise ValueError('Saved configuration changed')
        for name, digest in manifest['source_sha256'].items():
            if sha256(run / 'source' / name) != digest:
                raise ValueError(f'Source snapshot changed: {name}')
        for name, digest in manifest.get('artifacts_sha256', {}).items():
            if sha256(run / name) != digest:
                raise ValueError(f'Checkpoint or result changed: {name}')
        data_dir = (args.data_dir or Path(manifest['data_dir'])).resolve()
        if cfg.get('control'):
            reference = (args.reference_run or Path(manifest['reference']['path'])).resolve()
            _, reference_manifest = verify_reference(reference)
            if sha256(reference / 'run_manifest.json') != manifest['reference']['manifest_sha256']:
                raise ValueError('Reference differs from original control run')
        elif args.reference_run:
            parser.error('--reference-run is only used for controls')
    else:
        if args.evaluation == 'official-test' and args.folds is not None:
            parser.error('--evaluation official-test uses the entire train; omit --folds')
        cfg = json.loads((ROOT / 'configs/ablation_plan.json').read_text())
        cfg.update(device=args.device or 'cuda', selected_folds=args.folds or [0,1,2],
                   farms=args.farms or cfg['farms'], seed=args.seed if args.seed is not None else 42,
                   threads=args.threads if args.threads is not None else cfg['threads'], smoke=args.smoke)
        if not 0 <= cfg['seed'] < 2**32 or cfg['threads'] < 1:
            parser.error('Use a seed in [0, 2**32) and positive thread counts')
        if len(set(cfg['farms'])) != len(cfg['farms']) or len(set(cfg['selected_folds'])) != len(cfg['selected_folds']):
            parser.error('Duplicate farm or fold')
        if args.evaluation == 'official-test':
            cfg.pop('folds')
            cfg.update(protocol='official_test_two_stage_factorial', selected_folds=['official_test'],
                       primary_metric='official_test_RMSE_after_fixed_adaptation',
                       training_partition='entire supplied train CSV',
                       scoring='separate score_ablation_test.py after all predictions are saved')
        if args.smoke:
            cfg.update(teacher_epochs=1, student_epochs=2, average_last=2,
                       adaptation_epochs=1, hidden_size=8, threads=1)
        if args.control:
            if args.reference_run is None or args.folds is not None or args.evaluation == 'historical':
                parser.error('Controls require --reference-run and official-test evaluation')
            reference = args.reference_run.resolve()
            reference_cfg, reference_manifest = verify_reference(reference)
            check_reference_implementation(reference)
            for key, value in [('seed', args.seed), ('device', args.device), ('threads', args.threads), ('farms', args.farms)]:
                if value is not None and value != reference_cfg[key]:
                    parser.error(f'Control {key} must match the reference')
            if args.smoke != reference_cfg['smoke']:
                parser.error('Control and reference must both be formal or both smoke')
            cfg = dict(reference_cfg, control=args.control)
            if args.control == 'public-teacher':
                cfg.update(cases=['kd_attention_off', 'kd_attention_on'],
                           teacher_inputs='public_channels_in_full_width_with_zero_privileged_channels')
            elif args.control == 'direct-interval':
                cfg.update(cases=['direct_interval_attention_off', 'direct_interval_attention_on'],
                           interval_supervision_weight=reference_cfg['regime_weight'],
                           teacher_inputs='none', teacher_attention=False)
            elif args.control == 'epoch20-continuation':
                cfg.update(prediction_stages=['epoch20', 'adapted'],
                           continuation_start='saved_base_epoch20_weights')
        elif args.reference_run:
            parser.error('--reference-run requires --control')
        data_dir = (args.data_dir or ROOT / 'data/raw/competition').resolve()
        status, revision = capture(['git','status','--porcelain']), capture(['git','rev-parse','HEAD'])
        if not args.smoke and (status.get('returncode') != 0 or status['stdout'].strip() or revision.get('returncode') != 0):
            raise RuntimeError('Use committed code with a clean worktree for a formal run')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        run = (args.output_dir or ROOT / 'outputs' /
               f'{"smoke_" if args.smoke else ""}{"official_test_" if args.evaluation == "official-test" else ""}ablation_{stamp}_{uuid.uuid4().hex[:8]}').resolve()
        manifest = dict(protocol=cfg['protocol'], status='created', git=revision,
                        source_sha256={}, attempts=[], data_dir=str(data_dir), started_utc=stamp)
        if args.control:
            manifest['reference'] = dict(path=str(reference),
                manifest_sha256=sha256(reference / 'run_manifest.json'),
                config_sha256=reference_manifest['config_sha256'])
    records = verify_inputs(data_dir, cfg['farms'])
    if args.resume and manifest['data'] != records:
        raise ValueError('Resume input hashes differ')
    if cfg.get('control') and records != reference_manifest['data']:
        raise ValueError('Control data must match reference data')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['OMP_NUM_THREADS'] = str(cfg['threads'])
    os.environ['MKL_NUM_THREADS'] = str(cfg['threads'])
    os.environ['PYTHONHASHSEED'] = str(cfg['seed'])
    import torch
    if cfg['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this Python environment; check the PyTorch installation')
    current = environment(cfg)
    if cfg.get('control') and current['critical'] != json.loads((reference / 'environment.json').read_text())['critical']:
        raise ValueError('Run controls in the same device and package environment as the reference')
    if args.resume:
        if current['critical'] != json.loads((run / 'environment.json').read_text())['critical']:
            raise ValueError('Resume requires the same device and critical package versions')
    else:
        run.mkdir(parents=True, exist_ok=False)
        source = run / 'source'
        source.mkdir()
        for name in ['scripts','src','configs']:
            shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        manifest['source_sha256'] = {str(p.relative_to(source)):sha256(p)
                                     for p in source.rglob('*') if p.is_file()}
        write_json(run / 'resolved_config.json', cfg)
        manifest['config_sha256'] = sha256(run / 'resolved_config.json')
        write_json(run / 'environment.json', current)
    manifest.update(data=records, data_dir=str(data_dir), status='running')
    manifest['attempts'].append(dict(started_utc=datetime.now(timezone.utc).isoformat(), resume=bool(args.resume)))
    write_json(run / 'run_manifest.json', manifest)
    print(f'Run directory: {run}', flush=True)
    cells = len(cfg['farms']) * len(cfg['selected_folds'])
    if cfg.get('control') in ['complete-continuation', 'epoch20-continuation']:
        print(f'{cells*len(cfg["cases"])} short continuations; reuse saved starting weights and Teachers', flush=True)
    elif cfg.get('control') == 'direct-interval':
        print(f'{cells*len(cfg["cases"])} Direct+interval models; shared inputs, no Teacher fits', flush=True)
    else:
        print(f'{cells} Teacher fits; {len(cfg["cases"])*cells} two-stage deployment models', flush=True)
    print(f'seed={cfg["seed"]}; control={cfg.get("control", "factorial")}; smoke={cfg["smoke"]}', flush=True)
    try:
        for farm in cfg['farms']:
            for fold in cfg['selected_folds']:
                worker = 'paper_control_worker.py' if cfg.get('control') in [
                    'direct-interval', 'epoch20-continuation'] else 'ablation_worker.py'
                command = [sys.executable, str(run / 'source/scripts' / worker),
                    '--run-dir', str(run), '--data-dir', str(data_dir), '--farm', farm, '--fold', str(fold)]
                if cfg.get('control'):
                    command.extend(['--reference-run', str(reference)])
                with (run / f'{farm}_fold_{fold}.log').open('a') as log:
                    log.write('COMMAND '+json.dumps(command)+'\n')
                    log.flush()
                    process = subprocess.Popen(command, cwd=run / 'source', env=dict(os.environ,PYTHONUNBUFFERED='1'),
                                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    try:
                        for line in process.stdout:
                            print(line, end='', flush=True)
                            log.write(line)
                            log.flush()
                        if process.wait():
                            raise RuntimeError(f'{farm} fold {fold} failed; see {log.name}')
                    except BaseException:
                        if process.poll() is None:
                            process.terminate()
                            process.wait()
                        raise
                aggregate(run, cfg)
        if not aggregate(run, cfg)['complete']:
            raise RuntimeError('Incomplete ablation coverage')
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed', error=repr(error))
        raise
    finally:
        manifest['attempts'][-1].update(finished_utc=datetime.now(timezone.utc).isoformat(),status=manifest['status'])
        manifest['artifacts_sha256'] = {str(p.relative_to(run)):sha256(p)
            for p in (run / 'results').rglob('*') if p.is_file() and not p.name.endswith('.tmp')}
        write_json(run / 'run_manifest.json', manifest)
    print(f'COMPLETE {run}', flush=True)


if __name__ == '__main__':
    main()
