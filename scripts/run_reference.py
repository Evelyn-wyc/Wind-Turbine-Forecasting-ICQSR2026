"""Execute the reference factorial from a source snapshot with a unique run record."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def capture(command):
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
        return {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'error': str(error)}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify_data(directory):
    expected = json.loads((ROOT / 'data/manifest.json').read_text())['files']
    for name, record in expected.items():
        path = directory / name
        if not path.is_file() or sha256(path) != record['sha256']:
            raise ValueError(f'Data absent or hash mismatch: {path}')
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--farm', choices=['all', 'WF1', 'WF2'], default='all')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/raw/competition')
    parser.add_argument('--smoke', action='store_true', help='Tiny integration check; not a paper result.')
    args = parser.parse_args()
    git_status = capture(['git', 'status', '--porcelain'])
    revision = capture(['git', 'rev-parse', 'HEAD'])
    if not args.smoke and (git_status.get('returncode') != 0 or git_status['stdout'].strip()
                           or revision.get('returncode') != 0):
        raise RuntimeError('Commit the project before a formal run. Smoke checks permit a dirty tree.')
    plan = json.loads((ROOT / 'configs/reference.json').read_text())
    # This file describes the frozen reference, not arbitrary configurable new methods.
    sys.path.insert(0, str(ROOT / 'src/competition_original'))
    import train as original_train
    previous = sys.argv
    try:
        sys.argv = [previous[0]]
        defaults = original_train.parse_args()
    finally:
        sys.argv = previous
    for key in ['teacher_epochs', 'student_epochs', 'smooth_l1_weight', 'mse_weight',
                'distill_weight', 'regime_weight', 'smooth_weight']:
        if getattr(defaults, key) != plan[key]:
            raise ValueError(f'Reference config/default mismatch: {key}')
    seeds = args.seeds or plan['seeds']
    if len(seeds) != len(set(seeds)):
        raise ValueError('Seeds must be unique')
    data_dir = args.data_dir.resolve()
    data_record = verify_data(data_dir)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run = ROOT / 'outputs' / f'{"smoke" if args.smoke else "reference"}_{stamp}_{uuid.uuid4().hex[:8]}'
    run.mkdir(parents=True, exist_ok=False)
    source = run / 'source'
    source.mkdir()
    for directory in ['scripts', 'src', 'configs']:
        shutil.copytree(ROOT / directory, source / directory, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    import torch
    environment = {
        'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
        'packages': sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()),
        'torch': torch.__version__, 'cuda_build': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'torch_threads': torch.get_num_threads(),
        'nvidia_smi': capture(['nvidia-smi']),
        'env': {k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG',
                 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONHASHSEED']},
        'determinism': 'Reference uses warn_only=True; bitwise GPU reproducibility is not guaranteed.'
    }
    commands = []
    for seed in seeds:
        cmd = [sys.executable, str(source / 'scripts/run_competition_original.py'),
               '--seed', str(seed), '--farm', args.farm, '--suite', 'core', '--device', args.device,
               '--data-dir', str(data_dir), '--output-dir', str(run / 'results')]
        if args.smoke:
            cmd.append('--quick')
        commands.append(cmd)
    manifest = {'run_id': run.name, 'started_utc': stamp, 'status': 'running', 'git': revision,
                'git_status': git_status, 'protocol': plan, 'commands': commands, 'data': data_record,
                'source_sha256': {str(p.relative_to(source)): sha256(p) for p in source.rglob('*') if p.is_file()},
                'smoke': args.smoke, 'seeds': seeds, 'farm_sequence': args.farm}
    write_json(run / 'environment.json', environment)
    write_json(run / 'run_manifest.json', manifest)
    print(f'Run directory: {run}', flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    try:
        for seed, command in zip(seeds, commands):
            print(f'RUN seed={seed}: {command}', flush=True)
            with (run / f'seed_{seed}.log').open('w', encoding='utf-8') as log:
                log.write(json.dumps(command) + '\n')
                log.flush()
                process = subprocess.Popen(command, cwd=source, env=env, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1)
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    if process.wait() != 0:
                        raise RuntimeError(f'seed {seed} failed; see {log.name}')
                except BaseException:
                    if process.poll() is None:
                        process.terminate()
                        process.wait()
                    raise
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        manifest['error'] = repr(error)
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        manifest['artifacts_sha256'] = {str(p.relative_to(run)): sha256(p)
            for p in (run / 'results').rglob('*') if p.is_file()}
        write_json(run / 'run_manifest.json', manifest)
    print(f'COMPLETE {run}', flush=True)


if __name__ == '__main__':
    main()
