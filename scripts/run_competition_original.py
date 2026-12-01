"""Run the archived submission Soft and a paired public-input Direct baseline."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / 'src' / 'competition_original'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SNAPSHOT))

import numpy as np
import pandas as pd
import torch
import model as original_model
import train as original_train
from config import FARMS, TARGET_COL, TIME_COL, status_to_index
from data import contiguous_segments, maybe_sample_windows, prepare_farm_data, window_starts_from_segments
from validation import flatten_prediction_to_rows
from src.competition_data import read_and_verify_test_truth


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


def train_direct(student, loader, turbine_ids, args, device):
    # No Teacher argument, forward call, output loss, or regime KL.
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for epoch in range(args.student_epochs):
        student.train()
        loss_sum, count = 0.0, 0
        for batch in loader:
            batch = original_model.to_device(batch, device)
            out = student(batch['x_visible'], turbine_ids, batch['status'], batch['wind'])
            loss = original_model.power_loss(out['pred'], batch['y'], args.smooth_l1_weight, args.mse_weight)
            loss = loss + args.smooth_weight * original_model.smoothness_loss(out['pred'])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * batch['y'].numel()
            count += batch['y'].numel()
        original_model.log(f'  direct epoch {epoch+1}/{args.student_epochs} loss={loss_sum/count:.6f}')


def train_pair(data, starts, args, device):
    """Leave original Soft and the RNG stream for subsequent farms unchanged."""
    original_student_fit = original_model.train_student
    captured = {}

    def paired_fit(student, teacher, loader, turbine_ids, options, target_device):
        direct = copy.deepcopy(student)
        before, order = rng_state(), loader.generator.get_state().clone()
        original_student_fit(student, teacher, loader, turbine_ids, options, target_device)
        after, final_order = rng_state(), loader.generator.get_state().clone()
        restore_rng(before)
        loader.generator.set_state(order)
        try:
            train_direct(direct, loader, turbine_ids, options, target_device)
        finally:
            restore_rng(after)
            loader.generator.set_state(final_order)
        captured['direct'] = direct

    original_model.train_student = paired_fit
    try:
        teacher, soft, scaler = original_model.train_teacher_student(data, starts, args, device)
    finally:
        original_model.train_student = original_student_fit
    return teacher, soft, captured['direct'], scaler


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--farm', choices=['all', 'WF1', 'WF2'], default='all')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data/raw/competition')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/competition_original_gpu')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cuda')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--suite', choices=['core', 'loss', 'reference', 'all'], default='core')
    parser.add_argument('--feature-weight', type=float, default=.1)
    parser.add_argument('--reconstruction-weight', type=float, default=.1)
    cli = parser.parse_args()
    previous_argv = sys.argv
    sys.argv = [sys.argv[0], '--skip-validation', '--no-progress', '--data-dir', str(cli.data_dir),
                '--random-state', str(cli.seed), '--device', cli.device]
    try:
        base = original_train.parse_args()
    finally:
        sys.argv = previous_argv
    if cli.quick:
        base.teacher_epochs = base.student_epochs = 1
        base.max_windows = 2
        base.wf1_hidden_size = base.wf2_hidden_size = 8
    original_model.seed_everything(cli.seed, deterministic=base.deterministic)
    device = original_model.choose_device(cli.device)
    original_model.log_device_info(device)
    directory = cli.output_dir / ('smoke' if cli.quick else 'full') / cli.suite / f'seed_{cli.seed}'
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {p.name: sha256(p) for p in sorted(SNAPSHOT.glob('*.py'))}
    hashes['runner'] = sha256(Path(__file__))
    hashes['extensions'] = sha256(Path(__file__).with_name('competition_original_extensions.py'))
    hashes['focused'] = sha256(Path(__file__).with_name('competition_focused.py'))
    rows = []
    for farm in (list(FARMS) if cli.farm == 'all' else [cli.farm]):
        args = original_train.farm_args(base, farm)
        out = directory/farm
        out.mkdir(exist_ok=True)
        if (out/'complete.json').exists():
            raise RuntimeError(f'Completed result exists: {out}. Use a different output directory for a rerun.')
        data = prepare_farm_data(farm, FARMS[farm], args)
        starts = window_starts_from_segments(contiguous_segments(data.train_pack.times), args.horizon, args.stride)
        starts = maybe_sample_windows(starts, args.max_windows, args.random_state)
        manifest = dict(seed=cli.seed, farm=farm, quick=cli.quick, config=vars(args), source_sha256=hashes,
                        training_scope='full_official_train', evaluation='official_test',
                        student_features=data.visible_cols, teacher_features=data.full_cols,
                        training_windows=len(starts), target_scale=float(data.target_scale),
                        farm_sequence=cli.farm, paired_initialization=True, paired_batch_order=True,
                        suite=cli.suite, teacher_attention=True, attention_off_retains_farm_statistics=True,
                        extended_teacher_epochs=2 if cli.quick else 20,
                        feature_weight=cli.feature_weight, reconstruction_weight=cli.reconstruction_weight,
                        reconstruction_targets=[n for n in data.full_cols if n not in data.visible_cols],
                        data_sha256={name: sha256(cli.data_dir/name) for name in
                                     [f'{farm}_train.csv', f'{farm}_test.csv', f'ICQSR2026_{farm}_test.xlsx']})
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print(f'RUN {farm} seed={cli.seed} windows={len(starts)} teacher={args.teacher_epochs} soft={args.student_epochs} direct={args.student_epochs} quick={cli.quick}', flush=True)
        replay = None
        if cli.suite in {'core', 'loss'}:
            from competition_focused import fit_core, fit_losses
            if cli.suite == 'core':
                teachers, networks, scaler, replay = fit_core(sys.modules[__name__], data, starts, args, device)
            else:
                source = directory.parent.parent/'core'/directory.name/farm
                if not (source/'complete.json').exists():
                    raise ValueError(f'Complete core run required: {source}')
                reference = json.loads((source/'manifest.json').read_text())
                for key in ['seed', 'farm', 'quick', 'config', 'source_sha256', 'data_sha256',
                            'student_features', 'teacher_features', 'training_windows', 'farm_sequence']:
                    if reference[key] != manifest[key]:
                        raise ValueError(f'Core reuse mismatch: {key}')
                manifest['core_models_sha256'] = sha256(source/'models.pt')
                (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
                teachers, networks, scaler, replay = fit_losses(sys.modules[__name__], data, starts, args, device, source/'models.pt')
        elif cli.suite == 'all':
            from competition_original_extensions import train_suite
            teachers, networks, scaler = train_suite(sys.modules[__name__], data, starts, args, device,
                                                     2 if cli.quick else 20, cli.feature_weight, cli.reconstruction_weight)
        else:
            teacher, soft, direct, scaler = train_pair(data, starts, args, device)
            teachers = {'teacher10': teacher}
            networks = {'soft_teacher10_attention_on': soft, 'direct_no_teacher_attention_on': direct}
        torch.save(dict(teachers={n: m.state_dict() for n, m in teachers.items()},
                        models={n: m.state_dict() for n, m in networks.items()},
                        replay=replay,
                        scaler=vars(scaler), config=vars(args), target_scale=data.target_scale), out/'models.pt')
        # Truth is opened only after fitting; never passed to training or preprocessing.
        template = data.test_template_df.copy()
        template[TIME_COL] = pd.to_datetime(template[TIME_COL])
        truth = read_and_verify_test_truth(cli.data_dir/f'ICQSR2026_{farm}_test.xlsx', template)
        farm_rows = []
        for name, network in networks.items():
            pred = original_model.predict_test(data, network, scaler, args, device)
            if args.hard_status_gate:
                pred[data.test_pack.status_idx != status_to_index(8)] = 0.0
            prediction = flatten_prediction_to_rows(data.test_pack, pred, data.test_template_df)
            if not np.isfinite(prediction).all():
                raise ValueError('Nonfinite test predictions')
            frame = template.copy()
            frame[TARGET_COL] = prediction
            frame.to_csv(out/f'{name}_predictions.csv', index=False)
            error = prediction.astype('float64') - truth.astype('float64')
            row = dict(farm=farm, seed=cli.seed, method=name, rows=len(error),
                       rmse_kw=float(np.sqrt(np.mean(error**2))), mae_kw=float(np.mean(np.abs(error))),
                       bias_kw=float(np.mean(error)))
            rows.append(row)
            farm_rows.append(row)
            print('TEST', row, flush=True)
        pd.DataFrame(farm_rows).to_csv(out/'metrics.csv', index=False)
        (out/'complete.json').write_text(json.dumps(dict(metrics=farm_rows, manifest_sha256=sha256(out/'manifest.json')), indent=2))
        del teachers, networks, data
    pd.DataFrame(rows).to_csv(directory/'metrics.csv', index=False)
    from aggregate_competition_original import aggregate
    aggregate(directory.parent)


if __name__ == '__main__':
    main()
