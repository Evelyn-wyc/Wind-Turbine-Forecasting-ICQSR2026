"""Sequential follow-ups: seeds 17/29, equal-budget continuation, public Teacher.

Automatically resumes incomplete child runs and skips verified completed ones.
Training never opens test truth workbooks. Score with --stage score afterwards.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from run_ablation import verify_reference, verify_inputs, check_reference_implementation
from run_reference import capture, sha256, write_json
from run_study import environment

ROOT = Path(__file__).resolve().parents[1]
JOBS = ['seed_17', 'seed_29', 'complete_continuation_seed42', 'public_teacher_seed42']
FIELDS = ['teacher_epochs', 'student_epochs', 'average_last', 'adaptation_epochs', 'lr',
    'adaptation_lr', 'weight_decay', 'horizon', 'stride', 'batch_size', 'hidden_size',
    'turbine_emb_dim', 'status_emb_dim', 'num_regimes', 'gate_floor', 'calib_scale_range',
    'calib_bias_range', 'residual_range', 'bias_head', 'smooth_l1_weight', 'mse_weight',
    'smooth_weight', 'distill_weight', 'regime_weight', 'threads', 'device', 'farms', 'smoke']


def verify_child(run, reference_cfg, job, reference):
    manifest = json.loads((run/'run_manifest.json').read_text())
    cfg = json.loads((run/'resolved_config.json').read_text())
    if manifest['protocol'] != 'official_test_two_stage_factorial':
        raise ValueError(f'Wrong experiment in {run}')
    if sha256(run/'resolved_config.json') != manifest['config_sha256']:
        raise ValueError(f'Configuration changed in {run}')
    for field in FIELDS:
        if cfg[field] != reference_cfg[field]:
            raise ValueError(f'{job}: {field} differs from the reference')
    control = {'complete_continuation_seed42': 'complete-continuation',
               'public_teacher_seed42': 'public-teacher'}.get(job)
    seed = int(job.split('_')[-1]) if job.startswith('seed_') else 42
    cases = ['kd_attention_off', 'kd_attention_on'] if control == 'public-teacher' else reference_cfg['cases']
    if cfg['seed'] != seed or cfg.get('control') != control or cfg['cases'] != cases:
        raise ValueError(f'{job}: experiment identity differs')
    if control and manifest['reference']['manifest_sha256'] != sha256(reference/'run_manifest.json'):
        raise ValueError('Different reference checkpoints')
    for root, entries in [(run/'source', manifest['source_sha256']), (run, manifest.get('artifacts_sha256', {}))]:
        for name, digest in entries.items():
            if sha256(root/name) != digest:
                raise ValueError(f'Missing/modified child artifact: {root/name}')
    return manifest['status'] == 'complete'


def stream(command, log):
    message = 'COMMAND '+json.dumps(command)+'\n'
    print(message, end='', flush=True)
    log.write(message)
    log.flush()
    proc = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED='1'),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        start_new_session=True)
    try:
        for line in proc.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        if proc.wait():
            raise RuntimeError(f'Command failed; completed checkpoints are retained: {command[1]}')
    except BaseException:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['main', 'teacher', 'all', 'score'], default='main')
    p.add_argument('--reference-run', type=Path, default=ROOT/'outputs/official_test_ablation_seed42')
    p.add_argument('--output-dir', type=Path, default=ROOT/'outputs/official_test_followups')
    p.add_argument('--data-dir', type=Path, default=ROOT/'data/raw/competition')
    p.add_argument('--export-dir', type=Path, help='Optional small evidence export; only with --stage score')
    args = p.parse_args()
    reference, out, data = args.reference_run.resolve(), args.output_dir.resolve(), args.data_dir.resolve()
    cfg, ref_manifest = verify_reference(reference)
    if args.export_dir and args.stage != 'score':
        p.error('--export-dir is only used with --stage score')
    if verify_inputs(data, cfg['farms']) != ref_manifest['data']:
        raise ValueError('Follow-up data differs from reference data')
    if cfg['seed'] != 42 or set(cfg['farms']) != {'WF1', 'WF2'}:
        raise ValueError('Follow-ups require the two-farm seed-42 reference')
    if args.stage != 'score':
        check_reference_implementation(reference)
        if environment(cfg)['critical'] != json.loads((reference/'environment.json').read_text())['critical']:
            raise ValueError('Train follow-ups in the same device and package environment as seed 42')
    if out == reference or reference in out.parents:
        raise ValueError('Place follow-ups outside the original reference run')
    identity = dict(protocol='official_test_followups', reference_manifest_sha256=sha256(reference/'run_manifest.json'),
        reference_config_sha256=ref_manifest['config_sha256'], additional_seeds=[17, 29],
        controls=['complete-continuation', 'public-teacher'], smoke=cfg['smoke'])
    if out.exists():
        if json.loads((out/'followup_plan.json').read_text()) != identity:
            raise ValueError('Output directory belongs to a different plan/reference')
    else:
        out.mkdir(parents=True)
        write_json(out/'followup_plan.json', identity)
    jobs = {'main': JOBS[:3], 'teacher': JOBS[3:], 'all': JOBS, 'score': []}[args.stage]
    # Check launch defaults before any expensive fitting; controls derive the reference config.
    defaults = json.loads((ROOT/'configs/ablation_plan.json').read_text())
    if cfg['smoke']:
        defaults.update(teacher_epochs=1, student_epochs=2, average_last=2,
                        adaptation_epochs=1, hidden_size=8, threads=1)
    for key in FIELDS:
        if key not in ['device', 'farms', 'smoke'] and defaults[key] != cfg[key]:
            raise ValueError(f'Current launch defaults differ from reference: {key}')
    events_path = out/'events.json'
    events = json.loads(events_path.read_text()) if events_path.exists() else []
    event = dict(stage=args.stage, started_utc=datetime.now(timezone.utc).isoformat(),
                 reference=str(reference), git=capture(['git', 'rev-parse', 'HEAD']),
                 orchestrator_sha256=sha256(Path(__file__)), status='running')
    events.append(event)
    write_json(events_path, events)
    with (out/'run.log').open('a', encoding='utf-8') as log:
        try:
            for job in jobs:
                run = out/job
                control = {'complete_continuation_seed42': 'complete-continuation',
                           'public_teacher_seed42': 'public-teacher'}.get(job)
                command = [sys.executable, str(ROOT/'scripts/run_ablation.py')]
                if run.exists():
                    if verify_child(run, cfg, job, reference):
                        message = f'SKIP verified complete {job}\n'
                        print(message, end='', flush=True)
                        log.write(message)
                        continue
                    command.extend(['--resume', str(run), '--data-dir', str(data)])
                    if control:
                        command.extend(['--reference-run', str(reference)])
                else:
                    command.extend(['--evaluation', 'official-test', '--device', cfg['device'],
                                    '--output-dir', str(run), '--data-dir', str(data)])
                    if control:
                        command.extend(['--control', control, '--reference-run', str(reference)])
                    else:
                        command.extend(['--seed', job.split('_')[-1]])
                    if cfg['smoke']:
                        command.append('--smoke')
                stream(command, log)
                if not verify_child(run, cfg, job, reference):
                    raise ValueError(f'Run did not complete: {job}')
            if args.stage == 'score':
                command = [sys.executable, str(ROOT/'scripts/aggregate_ablation_followups.py'),
                    '--reference-run', str(reference), '--output-dir', str(out), '--data-dir', str(data)]
                if args.export_dir:
                    command.extend(['--export-dir', str(args.export_dir.resolve())])
                stream(command, log)
            event['status'] = 'complete'
        except BaseException as error:
            event.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=repr(error))
            raise
        finally:
            event['finished_utc'] = datetime.now(timezone.utc).isoformat()
            write_json(events_path, events)
    print(f'COMPLETE stage={args.stage}; logs: {out/"run.log"}', flush=True)
    if args.stage != 'score':
        print('Predictions saved. Run the same entry with --stage score where truth workbooks are available.', flush=True)


if __name__ == '__main__':
    main()
