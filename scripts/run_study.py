"""Run/resume the frozen full-train/test study from an immutable source snapshot."""
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import uuid
from run_reference import capture, sha256, verify_data, write_json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.study.protocol import validate


def aggregate(run):
    subprocess.run([sys.executable, str(run / 'source/scripts/aggregate_study.py'), str(run)], check=True)


def environment(cfg):
    import torch
    critical = {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'pandas', 'scikit-learn']}
    critical.update(python=platform.python_version(), cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), device=cfg['device'], threads=cfg['threads'],
                    gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    return {'critical': critical, 'python': sys.version, 'executable': sys.executable,
            'platform': platform.platform(), 'nvidia_smi': capture(['nvidia-smi']),
            'packages': sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()),
            'env': {k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG',
                                                  'PYTHONHASHSEED', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']}}


def run_commands(commands, run, env):
    for command in commands:
        farm = command[command.index('--farm')+1]
        seed = command[command.index('--seed')+1]
        with (run / f'{farm}_seed_{seed}.log').open('a', encoding='utf-8') as log:
            header = f'COMMAND {json.dumps(command)}\n'
            print(header, end='', flush=True)
            log.write(header)
            log.flush()
            proc = subprocess.Popen(command, cwd=run / 'source', env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if proc.wait() != 0:
                    raise RuntimeError(f'{farm} seed={seed} failed: {log.name}')
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                raise
        aggregate(run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume', type=Path)
    p.add_argument('--device', choices=['cpu', 'cuda'])
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--farms', choices=['WF1', 'WF2'], nargs='+')
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data/raw/competition')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.resume:
        if args.device or args.seeds or args.farms or args.smoke:
            p.error('--resume uses the saved protocol; do not pass overrides')
        run = args.resume.resolve()
        manifest = json.loads((run / 'run_manifest.json').read_text())
        if manifest.get('protocol') != 'study':
            raise ValueError('Not a study run')
        cfg = json.loads((run / 'resolved_config.json').read_text())
        if sha256(run / 'resolved_config.json') != manifest['config_sha256']:
            raise ValueError('Saved protocol modified')
        for name, digest in manifest['source_sha256'].items():
            if sha256(run / 'source' / name) != digest:
                raise ValueError(f'Saved source modified: {name}')
    else:
        status, revision = capture(['git', 'status', '--porcelain']), capture(['git', 'rev-parse', 'HEAD'])
        if not args.smoke and (status.get('returncode') != 0 or status['stdout'].strip() or revision.get('returncode') != 0):
            raise RuntimeError('Commit the code/configuration before a formal study run')
        cfg = json.loads((ROOT / 'configs/study_plan.json').read_text())
        cfg['device'] = args.device or 'cuda'
        cfg['seeds'] = args.seeds or cfg['seeds']
        cfg['farms'] = args.farms or cfg['farms']
        cfg['smoke'] = args.smoke
        if len(set(cfg['seeds'])) != len(cfg['seeds']) or len(set(cfg['farms'])) != len(cfg['farms']):
            raise ValueError('Duplicate seed/farm')
        if args.smoke:
            cfg.update(teacher_epochs=1, student_epochs=1, hidden_size=8, threads=2)
            cfg['baselines']['hgb_iterations'] = 3
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        run = ROOT / 'outputs' / f'{"smoke_study" if args.smoke else "study"}_{stamp}_{uuid.uuid4().hex[:8]}'
        run.mkdir(parents=True, exist_ok=False)
        source = run / 'source'
        source.mkdir()
        for directory in ['src', 'scripts', 'configs']:
            shutil.copytree(ROOT / directory, source / directory,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        write_json(run / 'resolved_config.json', cfg)
        manifest = {'protocol': 'study', 'run_id': run.name, 'git': revision, 'git_status': status,
                    'smoke': args.smoke, 'started_utc': stamp, 'status': 'created', 'attempts': [],
                    'config_sha256': sha256(run / 'resolved_config.json'),
                    'source_sha256': {str(f.relative_to(source)): sha256(f) for f in source.rglob('*') if f.is_file()}}
        write_json(run / 'run_manifest.json', manifest)
    validate(cfg)
    data_dir = args.data_dir.resolve()
    data = verify_data(data_dir)
    if args.resume and manifest.get('data') != data:
        raise ValueError('Data differs from original run')
    manifest['data'] = data
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['OMP_NUM_THREADS'] = str(cfg['threads'])
    os.environ['MKL_NUM_THREADS'] = str(cfg['threads'])
    os.environ['PYTHONHASHSEED'] = '0'
    current_environment = environment(cfg)
    if args.resume:
        original_environment = json.loads((run / 'environment.json').read_text())
        if current_environment['critical'] != original_environment['critical']:
            raise ValueError('Resume environment mismatch; keep the original environment/device')
    else:
        write_json(run / 'environment.json', current_environment)
    manifest['environment_sha256'] = sha256(run / 'environment.json')
    commands = []
    for farm in cfg['farms']:
        for seed in cfg['seeds']:
            commands.append([sys.executable, str(run / 'source/scripts/study_worker.py'),
                             '--run-dir', str(run), '--data-dir', str(data_dir), '--device', cfg['device'],
                             '--farm', farm, '--seed', str(seed)])
    manifest['commands'] = commands
    manifest['status'] = 'running'
    manifest['attempts'].append({'started_utc': datetime.now(timezone.utc).isoformat(), 'resume': bool(args.resume)})
    write_json(run / 'run_manifest.json', manifest)
    print(f'Run directory: {run}', flush=True)
    print(f'Fits: {12*len(cfg["farms"])*len(cfg["seeds"])} neural + '
          f'{2*len(cfg["farms"])*len(cfg["seeds"])} statistical; smoke={cfg["smoke"]}', flush=True)
    try:
        run_commands(commands, run, dict(os.environ, PYTHONUNBUFFERED='1'))
        aggregate(run)
        if not json.loads((run / 'aggregated/coverage.json').read_text())['complete']:
            raise RuntimeError('Incomplete study coverage')
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        manifest['error'] = repr(error)
        raise
    finally:
        manifest['attempts'][-1]['finished_utc'] = datetime.now(timezone.utc).isoformat()
        manifest['attempts'][-1]['status'] = manifest['status']
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        manifest['artifacts_sha256'] = {str(f.relative_to(run)): sha256(f)
            for directory in ['results', 'aggregated'] for f in (run / directory).rglob('*')
            if f.is_file() and not f.name.endswith('.tmp')}
        manifest['artifacts_sha256'].update({f.name: sha256(f) for f in run.glob('*_seed_*.log')})
        write_json(run / 'run_manifest.json', manifest)
    print(f'COMPLETE {run}', flush=True)


if __name__ == '__main__':
    main()
