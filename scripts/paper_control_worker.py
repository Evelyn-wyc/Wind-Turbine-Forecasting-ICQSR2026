"""Shared-input interval supervision and saved-epoch continuation controls.

The original fit_stage is kept unchanged for source controls and continuations.
The interval loop mirrors its optimizer/RNG/averaging contract and reads only x.
Tests require a zero interval weight to match the original Direct bit for bit.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ablation_worker import (prepare_partitions, check_reference_preprocessing, make_model,
    fit_stage, evaluate, export_model, CompletePanel, Panel, TIME_COL, TARGET_COL, TURBINE_COL)
from src.masked_transfer import masked_transfer_objective, masked_mean
from src.study.runtime import configure, rng_state, restore_rng, atomic_save, atomic_json, parameter_hash


def interval_objective(out, batch, cfg):
    """True training-power intervals, never teacher outputs or exclusive inputs."""
    loss, terms = masked_transfer_objective(out, batch, SimpleNamespace(**cfg))
    if cfg['interval_supervision_weight'] == 0:
        return loss, terms
    valid = batch['observed'].bool() & torch.isfinite(batch['y'])
    y = batch['y'].masked_fill(~valid, 0.)
    labels = (y > .02).long() + (y > .25).long() + (y > .8).long()
    ce = F.cross_entropy(out['regime_logits'].reshape(-1, cfg['num_regimes']),
                         labels.reshape(-1), reduction='none').reshape_as(y)
    term = cfg['interval_supervision_weight'] * masked_mean(ce, valid)
    return loss + term, dict(terms, interval_supervision=term)


def fit_interval_stage(model, dataset, cfg, directory, epochs, lr,
                       average_last=0, stop_after_epoch=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = cfg['device']
    identity = dict(cfg=cfg, epochs=epochs, lr=lr, objective='direct_interval',
        average_last=average_last, attention=model.attention,
        initial_sha256=parameter_hash(model), teacher_sha256=None, coverage=dataset.coverage)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg['weight_decay'])
    generator = torch.Generator().manual_seed(cfg['seed'])
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True,
                        generator=generator, num_workers=0)
    ids = torch.arange(model.num_turbines, device=device)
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
            # Neither z nor teacher_observed enters this objective or model.
            batch = {k: cpu_batch[k].to(device) for k in ['x','y','status','wind','observed']}
            if not batch['observed'].any():
                continue
            out = model(batch['x'], ids, batch['status'], batch['wind'], batch['observed'])
            loss, _ = interval_objective(out, batch, cfg)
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
        history.append(dict(epoch=epoch, loss=total/count, optimizer_steps=steps,
                            observed_occurrences=count, seconds=time.monotonic()-began))
        atomic_save(checkpoint, dict(identity=identity, epoch=epoch, model=state,
            optimizer=optimizer.state_dict(), loader_rng=generator.get_state(), rng=rng_state(),
            history=history, average_sum=average_sum, average_count=average_count))
        pd.DataFrame(history).to_csv(directory/'history.csv', index=False)
        print(f'{directory.name} epoch={epoch}/{epochs} loss={total/count:.6f} '
              f'seconds={history[-1]["seconds"]:.1f}', flush=True)
        if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < epochs:
            return model, None, False
    averaged = None
    if average_last:
        if average_count != average_last:
            raise ValueError('Incomplete fixed parameter average')
        averaged = {key: value/average_count for key, value in average_sum.items()}
        atomic_save(directory/'average.pt', averaged)
    model.eval()
    atomic_json(directory/'complete.json', dict(epochs=epochs, parameter_sha256=parameter_hash(model)))
    return model, averaged, True


def load_epoch_weights(path, expected_epochs):
    """Use the last trained weights, not the tail sum stored beside them."""
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['epoch'] != expected_epochs or len(saved['history']) != expected_epochs:
        raise ValueError(f'Incomplete base checkpoint: {path}')
    return saved['model']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--reference-run', type=Path, required=True)
    p.add_argument('--farm', choices=['WF1','WF2'], required=True)
    p.add_argument('--fold', choices=['official_test'], required=True)
    args = p.parse_args()
    cfg = json.loads((args.run_dir/'resolved_config.json').read_text())
    control = cfg['control']
    if control not in ['direct-interval','epoch20-continuation']:
        raise ValueError('Unsupported paper control')
    reference = args.reference_run/'results'/args.farm/'fold_official_test'
    directory = args.run_dir/'results'/args.farm/'fold_official_test'
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'complete.json').exists():
        print(f'SKIP completed {args.farm}', flush=True)
        return
    train = pd.read_csv(args.data_dir/f'{args.farm}_train.csv')
    test = pd.read_csv(args.data_dir/f'{args.farm}_test.csv')
    data, metadata = prepare_partitions(train, test, cfg)
    metadata['raw_public_features'] = [c for c in test if c not in [TIME_COL,TARGET_COL,TURBINE_COL]]
    check_reference_preprocessing(metadata,
        torch.load(reference/'preprocessing.pt', map_location='cpu', weights_only=False))
    complete, restored = CompletePanel(data, metadata), Panel(data, metadata)
    if not cfg['smoke'] and restored.coverage['used_rows'] != len(data.train_df):
        raise ValueError('Continuation must cover all supplied training records')
    atomic_save(directory/'preprocessing.pt', metadata)
    atomic_json(directory/'data_protocol.json', dict(complete=complete.coverage, restored=restored.coverage,
        training='entire supplied train CSV', scoring='separate process after fitting'))
    teacher = None
    if control == 'epoch20-continuation':
        teacher = make_model(metadata, cfg, teacher=True)
        teacher.load_state_dict(load_epoch_weights(reference/'teacher/last.pt', cfg['teacher_epochs']))
        teacher.eval().requires_grad_(False)
    rows = []
    for case in cfg['cases']:
        case_dir = directory/case
        case_dir.mkdir(exist_ok=True)
        if (case_dir/'complete.json').exists():
            rows.extend(json.loads((case_dir/'complete.json').read_text())['metrics'])
            continue
        attention, kd = case.endswith('_on'), case.startswith('kd_')
        reference_case = case.replace('direct_interval_', 'direct_')
        student = make_model(metadata, cfg, attention=attention)
        initial = json.loads((reference/reference_case/'base/identity.json').read_text())
        if initial['initial_sha256'] != parameter_hash(student):
            raise ValueError('Deployment initialization differs from paired reference')
        if control == 'direct-interval':
            student, average, _ = fit_interval_stage(student, complete, cfg, case_dir/'base',
                cfg['student_epochs'], cfg['lr'], average_last=cfg['average_last'])
            student.load_state_dict(average)
            scores = [evaluate(data, metadata, None, student, cfg, case_dir, 'average')]
            student, _, _ = fit_interval_stage(student, restored, cfg, case_dir/'adaptation',
                cfg['adaptation_epochs'], cfg['adaptation_lr'])
        else:
            checkpoint = reference/reference_case/'base/last.pt'
            student.load_state_dict(load_epoch_weights(checkpoint, cfg['student_epochs']))
            atomic_json(case_dir/'start.json', dict(origin=str(checkpoint), epoch=cfg['student_epochs'],
                parameter_sha256=parameter_hash(student), optimizer='new AdamW'))
            scores = [evaluate(data, metadata, None, student, cfg, case_dir, 'epoch20')]
            student, _, _ = fit_stage(student, restored, cfg, case_dir/'adaptation',
                cfg['adaptation_epochs'], cfg['adaptation_lr'], teacher=teacher if kd else None)
        for stage in (['base','adaptation'] if control == 'direct-interval' else ['adaptation']):
            actual = pd.read_csv(case_dir/stage/'history.csv')
            previous = pd.read_csv(reference/reference_case/stage/'history.csv')
            for field in ['optimizer_steps','observed_occurrences']:
                if actual[field].tolist() != previous[field].tolist():
                    raise ValueError(f'Paired budget/observation count differs: {case}/{stage}/{field}')
        scores.append(evaluate(data, metadata, None, student, cfg, case_dir, 'adapted'))
        export_model(student, metadata, cfg, case_dir/'model.pt', attention)
        metrics = [dict(farm=args.farm, fold=args.fold, seed=cfg['seed'], case=case, **v) for v in scores]
        atomic_json(case_dir/'complete.json', dict(metrics=metrics,
            teacher_sha256=parameter_hash(teacher) if kd else None))
        rows.extend(metrics)
        print(json.dumps(metrics), flush=True)
        del student
    pd.DataFrame(rows).to_csv(directory/'metrics.csv', index=False)
    atomic_json(directory/'complete.json', dict(success=True, metrics=rows))


if __name__ == '__main__':
    main()
