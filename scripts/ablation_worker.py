"""Shared privileged Teacher and paired Students on a historical or official split."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src/competition_original'))
from data import FarmPreparedData, align_pack, contiguous_segments, window_starts_from_segments, fit_scaler
from features import engineer_features, TARGET_COL, TIME_COL, TURBINE_COL
from validation import flatten_prediction_to_rows
from run_masked_adaptation import Panel, CompletePanel
from src.masked_transfer import MaskedPowerNetwork, masked_transfer_objective, masked_mean
from src.study.runtime import configure, rng_state, restore_rng, atomic_save, atomic_json, parameter_hash


class PublicTeacherPanel(torch.utils.data.Dataset):
    """Use only public input tensors in a capacity-matched full-width Teacher.

    Both the Teacher fit and its Student guidance use this adapter. It constructs
    z from x, never selects values from the privileged z tensor, and uses only
    public observation availability for the Teacher's mask.
    """
    def __init__(self, panel, metadata):
        self.panel = panel
        self.width = len(metadata['full_cols'])
        self.positions = [metadata['full_cols'].index(c) for c in metadata['visible_cols']]
        self.coverage = dict(panel.coverage, teacher_source='public_only_zero_padded')

    def __len__(self):
        return len(self.panel)

    def __getitem__(self, index):
        batch = dict(self.panel[index])
        z = batch['x'].new_zeros((*batch['x'].shape[:-1], self.width))
        z[..., self.positions] = batch['x']
        batch.update(z=z, teacher_observed=batch['observed'].clone())
        return batch


def check_reference_preprocessing(metadata, saved):
    """Stop if a control no longer shares the reference's actual input protocol."""
    for key in ['starts', 'visible_cols', 'full_cols', 'turbines', 'target_scale']:
        if metadata[key] != saved[key]:
            raise ValueError(f'Reference preprocessing differs: {key}')
    for key in ['mean', 'std']:
        np.testing.assert_array_equal(metadata['scaler'][key], saved['scaler'][key])


def prepare_frames(frame, public_columns, split, cfg):
    """Split raw rows before all engineered features, target scales and input scalers."""
    frame = frame.copy()
    frame[TIME_COL] = pd.to_datetime(frame[TIME_COL])
    if frame.duplicated([TURBINE_COL, TIME_COL]).any():
        raise ValueError('Duplicate turbine/time rows')
    start, end, cutoff = [pd.Timestamp(split[k]) for k in
                          ['validation_start', 'validation_end', 'fit_strictly_before']]
    if start - cutoff < pd.Timedelta(hours=48) or end < start:
        raise ValueError('Historical split requires a 48-hour embargo')
    train = frame.loc[frame[TIME_COL] < cutoff].copy().reset_index(drop=True)
    validation = frame.loc[frame[TIME_COL].between(start, end)].copy().reset_index(drop=True)
    if train.empty or validation.empty:
        raise ValueError('Empty historical training or validation partition')
    public = validation[[c for c in public_columns if c != TARGET_COL]].copy()
    data, metadata = prepare_partitions(train, public, cfg)
    return data, metadata, validation[TARGET_COL].to_numpy(float)


def prepare_partitions(train, test, cfg):
    """Fit using train only; ignore any power column in the prediction template."""
    train, test = train.copy(), test.copy()
    for frame in [train, test]:
        frame[TIME_COL] = pd.to_datetime(frame[TIME_COL])
        if frame.empty or frame.duplicated([TURBINE_COL, TIME_COL]).any():
            raise ValueError('Empty partition or duplicate turbine/time rows')
    if train[TIME_COL].max() >= test[TIME_COL].min():
        raise ValueError('Training must precede the prediction period')
    excluded = {TIME_COL, TURBINE_COL, TARGET_COL}
    public_raw = [c for c in test.columns if c not in excluded]
    full_raw = [c for c in train.columns if c not in excluded]
    public = test.drop(columns=[TARGET_COL], errors='ignore')
    x, visible = engineer_features(train, public_raw)
    z, full = engineer_features(train, full_raw)
    vx, _ = engineer_features(public, public_raw, expected_cols=visible)
    turbines = sorted(train[TURBINE_COL].unique().astype(int).tolist())
    scale = float(train[TARGET_COL].quantile(.995))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid training-only power scale')
    train_pack = align_pack(train, turbines, x, z, TARGET_COL)
    test_pack = align_pack(public, turbines, vx, None, None)
    if len(test_pack.times) != cfg['horizon'] or len(test_pack.row_lookup) != len(public):
        raise ValueError('Prediction inputs must be a complete horizon for every turbine')
    if not (test_pack.times[1:] - test_pack.times[:-1] == pd.Timedelta(minutes=10)).all():
        raise ValueError('Prediction inputs are not continuous')
    data = FarmPreparedData(train, test, test.copy(), x, z, vx, visible, full,
                            turbines, scale, train_pack, test_pack)
    starts = window_starts_from_segments(contiguous_segments(train_pack.times),
                                         cfg['horizon'], cfg['stride'])
    if cfg.get('smoke'):
        starts = starts[:8]
    if not starts:
        raise ValueError('No complete training windows')
    scaler = fit_scaler(train_pack.x_visible, starts, cfg['horizon'])
    metadata = dict(config=cfg, starts=starts, scaler=vars(scaler), visible_cols=visible,
                    full_cols=full, turbines=turbines, target_scale=scale)
    return data, metadata


def make_model(metadata, cfg, attention=True, teacher=False):
    configure(cfg['seed'], cfg['threads'])
    kwargs = {k: cfg[k] for k in ['hidden_size', 'turbine_emb_dim', 'status_emb_dim',
        'num_regimes', 'gate_floor', 'calib_scale_range', 'calib_bias_range', 'residual_range']}
    return MaskedPowerNetwork(num_features=len(metadata['full_cols' if teacher else 'visible_cols']),
        num_turbines=len(metadata['turbines']), use_bias_head=cfg['bias_head'],
        attention=attention, **kwargs).to(cfg['device'])


def fit_stage(model, dataset, cfg, directory, epochs, lr, teacher=None,
              is_teacher=False, average_last=0, stop_after_epoch=None):
    """Atomic epoch resume, paired shuffles, and a fixed tail parameter average."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = cfg['device']
    identity = dict(cfg=cfg, epochs=epochs, lr=lr, is_teacher=is_teacher,
                    average_last=average_last, attention=model.attention,
                    initial_sha256=parameter_hash(model),
                    teacher_sha256=parameter_hash(teacher) if teacher is not None else None,
                    coverage=dataset.coverage)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg['weight_decay'])
    generator = torch.Generator().manual_seed(cfg['seed'])
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True,
                        generator=generator, num_workers=0)
    ids = torch.arange(model.num_turbines, device=device)
    args = SimpleNamespace(**cfg)
    if teacher is not None:
        teacher.eval().requires_grad_(False)
    configure(cfg['seed'], cfg['threads'])
    checkpoint = directory / 'last.pt'
    history, first_epoch, average_sum, average_count = [], 0, None, 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise ValueError(f'Resume identity mismatch: {directory}')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['loader_rng'])
        restore_rng(saved['rng'])
        history, first_epoch = saved['history'], saved['epoch']
        average_sum, average_count = saved['average_sum'], saved['average_count']
        print(f'RESUME {directory.name} epoch={first_epoch}/{epochs}', flush=True)
    atomic_json(directory / 'identity.json', identity)
    for epoch in range(first_epoch + 1, epochs + 1):
        began = time.monotonic()
        model.train()
        total, count, steps = 0., 0, 0
        for cpu_batch in loader:
            batch = {k: v.to(device) for k, v in cpu_batch.items()}
            if not batch['observed'].any():
                continue
            out = model(batch['z'] if is_teacher else batch['x'], ids,
                        batch['status'], batch['wind'], batch['observed'])
            guided = None
            if teacher is not None:
                with torch.no_grad():
                    guided = teacher(batch['z'], ids, batch['status'], batch['wind'],
                                     batch['teacher_observed'])
            loss, _ = masked_transfer_objective(out, batch, args, guided)
            if is_teacher:
                y = batch['y']
                regimes = (y > .02).long() + (y > .25).long() + (y > .8).long()
                ce = F.cross_entropy(out['regime_logits'].reshape(-1, cfg['num_regimes']),
                                     regimes.reshape(-1), reduction='none').reshape_as(y)
                loss = loss + cfg['regime_weight'] * masked_mean(ce, batch['observed'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss: {directory}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            n = int(batch['observed'].sum())
            total += float(loss.detach()) * n
            count += n
            steps += 1
        if not count:
            raise ValueError('No observed training labels')
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if average_last and epoch > epochs - average_last:
            if average_sum is None:
                average_sum = {k: torch.zeros_like(v) for k, v in state.items()}
            for key in state:
                average_sum[key].add_(state[key])
            average_count += 1
        history.append(dict(epoch=epoch, loss=total / count, optimizer_steps=steps,
                            observed_occurrences=count, seconds=time.monotonic() - began))
        atomic_save(checkpoint, dict(identity=identity, epoch=epoch, model=state,
            optimizer=optimizer.state_dict(), loader_rng=generator.get_state(), rng=rng_state(),
            history=history, average_sum=average_sum, average_count=average_count))
        pd.DataFrame(history).to_csv(directory / 'history.csv', index=False)
        print(f'{directory.name} epoch={epoch}/{epochs} loss={total/count:.6f} '
              f'seconds={history[-1]["seconds"]:.1f}', flush=True)
        if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < epochs:
            return model, None, False
    averaged = None
    if average_last:
        if average_count != average_last:
            raise ValueError('Incomplete fixed parameter average')
        averaged = {k: value / average_count for k, value in average_sum.items()}
        atomic_save(directory / 'average.pt', averaged)
    model.eval()
    atomic_json(directory / 'complete.json', dict(epochs=epochs, parameter_sha256=parameter_hash(model)))
    return model, averaged, True


def evaluate(data, metadata, truth, model, cfg, directory, stage):
    model.eval()
    device = cfg['device']
    pack = data.test_pack
    x = (pack.x_visible - metadata['scaler']['mean']) / metadata['scaler']['std']
    with torch.no_grad():
        pred = model(torch.from_numpy(x).unsqueeze(0).to(device),
            torch.arange(len(data.turbines), device=device),
            torch.from_numpy(pack.status_idx).unsqueeze(0).to(device),
            torch.from_numpy(pack.wind_raw).unsqueeze(0).to(device))['pred'][0].cpu().numpy()
    pred *= data.target_scale
    pred[pack.status_idx != 9] = 0.
    flat = flatten_prediction_to_rows(pack, pred, data.test_template_df)
    frame = data.test_template_df.copy()
    frame[TARGET_COL] = flat
    frame.to_csv(directory / f'{stage}_predictions.csv', index=False)
    if not np.isfinite(flat).all():
        raise ValueError('Nonfinite prediction')
    if truth is None:
        return dict(stage=stage, rows=len(flat))
    error = flat.astype(float) - truth
    if not np.isfinite(error).all():
        raise ValueError('Nonfinite historical prediction')
    return dict(stage=stage, rows=len(error), rmse_kw=float(np.sqrt(np.mean(error**2))),
                mae_kw=float(abs(error).mean()), bias_kw=float(error.mean()))


def export_model(model, metadata, cfg, path, attention):
    architecture = {k: cfg[k] for k in ['hidden_size', 'turbine_emb_dim', 'status_emb_dim',
        'num_regimes', 'gate_floor', 'calib_scale_range', 'calib_bias_range', 'residual_range']}
    architecture.update(num_features=len(metadata['visible_cols']), num_turbines=len(metadata['turbines']),
                        use_bias_head=cfg['bias_head'], attention=attention)
    atomic_save(path, dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
        architecture=architecture, teacher=False, x_scaler=metadata['scaler'], z_scaler=None,
        target_scale=metadata['target_scale'], turbines=metadata['turbines'],
        public_features=metadata['visible_cols'], raw_public_features=metadata['raw_public_features'],
        privileged_features=[], hard_status_gate=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--farm', choices=['WF1', 'WF2'], required=True)
    parser.add_argument('--fold', required=True)
    parser.add_argument('--reference-run', type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.run_dir / 'resolved_config.json').read_text())
    control = cfg.get('control', 'factorial')
    if (control != 'factorial') != bool(args.reference_run):
        raise ValueError('Control workers require their verified reference run')
    official = cfg['protocol'] == 'official_test_two_stage_factorial'
    if official and args.fold != 'official_test':
        raise ValueError('Official test requires the official_test cell')
    fold = args.fold if official else int(args.fold)
    split = dict(training='entire supplied train CSV', evaluation='official test') if official else cfg['folds'][args.farm][args.fold]
    directory = args.run_dir / 'results' / args.farm / f'fold_{args.fold}'
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'complete.json').exists():
        print(f'SKIP completed {args.farm} fold={args.fold}', flush=True)
        return
    configure(cfg['seed'], cfg['threads'])
    raw = pd.read_csv(args.data_dir / f'{args.farm}_train.csv')
    test_path = args.data_dir / f'{args.farm}_test.csv'
    columns = pd.read_csv(test_path, nrows=0).columns.tolist()
    if official:
        data, metadata = prepare_partitions(raw, pd.read_csv(test_path), cfg)
        truth = None
    else:
        data, metadata, truth = prepare_frames(raw, columns, split, cfg)
    del raw
    metadata['raw_public_features'] = [c for c in columns if c not in [TIME_COL,TURBINE_COL,TARGET_COL]]
    if args.reference_run:
        reference = args.reference_run / 'results' / args.farm / 'fold_official_test'
        check_reference_preprocessing(metadata, torch.load(reference/'preprocessing.pt', map_location='cpu', weights_only=False))
    complete, restored = CompletePanel(data, metadata), Panel(data, metadata)
    if official and not cfg.get('smoke') and restored.coverage['used_rows'] != len(data.train_df):
        raise ValueError('Official full-train adaptation must cover every supplied training row')
    atomic_json(directory / 'data_protocol.json', dict(split=split, complete=complete.coverage,
        restored=restored.coverage, fit_first=str(data.train_df[TIME_COL].min()),
        fit_last=str(data.train_df[TIME_COL].max()), target_scale=data.target_scale,
        public_features=metadata['visible_cols'], teacher_features=metadata['full_cols']))
    atomic_save(directory / 'preprocessing.pt', metadata)
    teacher = make_model(metadata, cfg, teacher=True)
    if control == 'complete-continuation':
        saved_teacher = torch.load(reference/'teacher/last.pt', map_location='cpu', weights_only=False)
        teacher.load_state_dict(saved_teacher['model'])
        (directory/'teacher').mkdir(exist_ok=True)
        shutil.copy2(reference/'teacher/last.pt', directory/'teacher/last.pt')
    else:
        if control == 'public-teacher':
            identity = json.loads((reference/'teacher/identity.json').read_text())
            if parameter_hash(teacher) != identity['initial_sha256']:
                raise ValueError('Public and privileged Teachers must have identical initial parameters')
            complete, restored = PublicTeacherPanel(complete, metadata), PublicTeacherPanel(restored, metadata)
        teacher, _, _ = fit_stage(teacher, complete, cfg, directory / 'teacher',
                                  cfg['teacher_epochs'], cfg['lr'], is_teacher=True)
    teacher.eval().requires_grad_(False)
    rows = []
    for case in cfg['cases']:
        attention, use_kd = case.endswith('_on'), case.startswith('kd_')
        case_dir = directory / case
        case_dir.mkdir(exist_ok=True)
        if (case_dir / 'complete.json').exists():
            rows.extend(json.loads((case_dir / 'complete.json').read_text())['metrics'])
            continue
        student = make_model(metadata, cfg, attention=attention)
        if args.reference_run:
            identity = json.loads((reference/case/'base/identity.json').read_text())
            if parameter_hash(student) != identity['initial_sha256']:
                raise ValueError('Control and reference Students must have identical initialization')
        if control == 'complete-continuation':
            average = torch.load(reference/case/'base/average.pt', map_location='cpu', weights_only=False)
            (case_dir/'base').mkdir(exist_ok=True)
            shutil.copy2(reference/case/'base/average.pt', case_dir/'base/average.pt')
            atomic_json(case_dir/'base/origin.json', dict(reference=str(reference/case),
                copied='base/average.pt', retrained=False))
        else:
            student, average, _ = fit_stage(student, complete, cfg, case_dir / 'base',
                cfg['student_epochs'], cfg['lr'], teacher=teacher if use_kd else None,
                average_last=cfg['average_last'])
        student.load_state_dict(average)
        scores = [evaluate(data, metadata, truth, student, cfg, case_dir, 'average')]
        continuation_panel = complete if control == 'complete-continuation' else restored
        student, _, _ = fit_stage(student, continuation_panel, cfg, case_dir / 'adaptation',
            cfg['adaptation_epochs'], cfg['adaptation_lr'], teacher=teacher if use_kd else None)
        if control == 'complete-continuation':
            current = pd.read_csv(case_dir/'adaptation/history.csv')
            previous = pd.read_csv(reference/case/'adaptation/history.csv')
            if current.optimizer_steps.sum() != previous.optimizer_steps.sum():
                raise ValueError('Continuation controls must match the reference optimization budget')
        scores.append(evaluate(data, metadata, truth, student, cfg, case_dir, 'adapted'))
        export_model(student, metadata, cfg, case_dir / 'model.pt', attention)
        metrics = [dict(farm=args.farm, fold=fold, seed=cfg['seed'], case=case, **s) for s in scores]
        atomic_json(case_dir / 'complete.json', dict(metrics=metrics, teacher_sha256=
                    parameter_hash(teacher) if use_kd else None))
        rows.extend(metrics)
        pd.DataFrame(rows).to_csv(directory / 'metrics.csv', index=False)
        print(json.dumps(metrics), flush=True)
        del student
    pd.DataFrame(rows).to_csv(directory / 'metrics.csv', index=False)
    atomic_json(directory / 'complete.json', dict(success=True, metrics=rows))


if __name__ == '__main__':
    main()
