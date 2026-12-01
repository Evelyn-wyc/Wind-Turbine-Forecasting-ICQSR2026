"""One farm/seed, fixed-budget training. This module never reads test labels."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ablation_worker import prepare_partitions, make_model, fit_stage, evaluate, export_model
from run_masked_adaptation import Panel, CompletePanel
from src.transfer_mechanisms import TeacherSourcePanel, transfer_objective
from src.study.runtime import (configure, rng_state, restore_rng, atomic_save,
                               atomic_json, parameter_hash, sha256)


def fit_transfer(model, dataset, cfg, directory, epochs, lr, teacher=None,
                 method='direct', average_last=0, stop_after_epoch=None):
    """Same optimizer, RNG order and schedule as ablation_worker.fit_stage.

    Only the objective dispatch and per-term logging are added. Paired parameter
    equality against that implementation is covered by CPU regression tests.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = dict(cfg=cfg, epochs=epochs, lr=lr, method=method,
        average_last=average_last, attention=model.attention,
        initial_sha256=parameter_hash(model),
        teacher_sha256=parameter_hash(teacher) if teacher is not None else None,
        coverage=dataset.coverage)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg['weight_decay'])
    generator = torch.Generator().manual_seed(cfg['seed'])
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True,
                        generator=generator, num_workers=0)
    ids = torch.arange(model.num_turbines, device=cfg['device'])
    if teacher is not None:
        teacher.eval().requires_grad_(False)
    configure(cfg['seed'], cfg['threads'])
    checkpoint = directory/'last.pt'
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
        print(f'RESUME {directory} epoch={first_epoch}/{epochs}', flush=True)
    atomic_json(directory/'identity.json', identity)
    for epoch in range(first_epoch+1, epochs+1):
        began = time.monotonic()
        model.train()
        total, count, steps, term_totals = 0., 0, 0, {}
        for cpu_batch in loader:
            batch = {k:v.to(cfg['device']) for k,v in cpu_batch.items()}
            if not batch['observed'].any():
                continue
            out = model(batch['x'], ids, batch['status'], batch['wind'], batch['observed'])
            guided = None
            if teacher is not None:
                with torch.no_grad():
                    guided = teacher(batch['z'], ids, batch['status'], batch['wind'],
                                     batch['teacher_observed'])
            loss, terms = transfer_objective(out, batch, cfg, guided, method)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss: {directory}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            n = int(batch['observed'].sum())
            total += float(loss.detach()) * n
            for key, value in terms.items():
                term_totals[key] = term_totals.get(key, 0.) + float(value.detach())*n
            count += n
            steps += 1
        if not count:
            raise ValueError('No observed training labels')
        state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if average_last and epoch > epochs-average_last:
            if average_sum is None:
                average_sum = {k:torch.zeros_like(v) for k,v in state.items()}
            for key in state:
                average_sum[key].add_(state[key])
            average_count += 1
        history.append(dict(epoch=epoch, loss=total/count, optimizer_steps=steps,
            observed_occurrences=count, seconds=time.monotonic()-began,
            **{f'loss_{k}':v/count for k,v in term_totals.items()}))
        atomic_save(checkpoint, dict(identity=identity, epoch=epoch, model=state,
            optimizer=optimizer.state_dict(), loader_rng=generator.get_state(), rng=rng_state(),
            history=history, average_sum=average_sum, average_count=average_count))
        pd.DataFrame(history).to_csv(directory/'history.csv', index=False)
        print(f'{directory.parent.name}/{directory.name} epoch={epoch}/{epochs} '
              f'loss={total/count:.6f} seconds={history[-1]["seconds"]:.1f}', flush=True)
        if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < epochs:
            return model, None, False
    averaged = None
    if average_last:
        if average_count != average_last:
            raise ValueError('Incomplete fixed parameter average')
        averaged = {k:v/average_count for k,v in average_sum.items()}
        atomic_save(directory/'average.pt', averaged)
    model.eval()
    atomic_json(directory/'complete.json', dict(epochs=epochs, parameter_sha256=parameter_hash(model)))
    return model, averaged, True


def probe(model, teacher, dataset, cfg, method):
    """Fixed train-only windows; output-gradient alignment is descriptive, not causal."""
    rows = []
    model.eval()
    ids = torch.arange(model.num_turbines, device=cfg['device'])
    for index in np.unique(np.linspace(0, len(dataset)-1, 3).round().astype(int)):
        batch = {k:v.unsqueeze(0).to(cfg['device']) for k,v in dataset[int(index)].items()}
        if not batch['observed'].any():
            continue
        with torch.no_grad():
            guided = None if teacher is None else teacher(batch['z'], ids, batch['status'],
                                                         batch['wind'], batch['teacher_observed'])
            output = model(batch['x'], ids, batch['status'], batch['wind'], batch['observed'])
        output = {k:v.detach() for k,v in output.items()}
        output['pred'].requires_grad_(True)
        loss, terms = transfer_objective(output, batch, cfg, guided, method)
        valid = batch['observed'].bool() & batch['teacher_observed'].bool()
        if not valid.any():
            continue
        s, y = output['pred'], batch['y']
        row = dict(window_index=int(index), rows=int(valid.sum()),
            student_rmse_kw=float((s[valid].detach()-y[valid]).square().mean().sqrt()*cfg['target_scale']),
            **{f'loss_{k}':float(v.detach()) for k,v in terms.items()})
        if guided is not None:
            t = guided['pred']
            row.update(teacher_rmse_kw=float((t[valid]-y[valid]).square().mean().sqrt()*cfg['target_scale']),
                bounded_active_fraction=float(((s[valid]-y[valid]).square()+cfg['bounded_margin'] >
                                                (t[valid]-y[valid]).square()).float().mean()),
                soft_quadratic_fraction=float(((s[valid].detach()-t[valid]).abs()<1).float().mean()),
                frequency_eligible_fraction=float(valid.all(dim=1).float().mean()))
            auxiliary = sum(v for k,v in terms.items() if k not in {'supervised','smoothness','regime_kd'})
            gs = torch.autograd.grad(terms['supervised'], s, retain_graph=True)[0][valid]
            ga = torch.autograd.grad(auxiliary, s, retain_graph=True)[0][valid]
            denominator = float(gs.norm()*ga.norm())
            row['power_output_gradient_cosine'] = float(gs.dot(ga))/denominator if denominator else None
            row['power_guidance_gradient_norm_ratio'] = float(ga.norm()/gs.norm()) if gs.norm() else None
        rows.append(row)
    return rows


def verified_complete(directory):
    path = directory/'complete.json'
    if not path.exists():
        return False
    info = json.loads(path.read_text())
    for relative, digest in info['artifacts_sha256'].items():
        if sha256(directory/relative) != digest:
            raise ValueError(f'Completed artifact changed: {directory/relative}')
    return True


def mark_complete(directory):
    files = {str(p.relative_to(directory)):sha256(p) for p in sorted(directory.rglob('*'))
             if p.is_file() and p != directory/'complete.json'}
    atomic_json(directory/'complete.json', dict(artifacts_sha256=files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--farm', choices=['WF1','WF2'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--suite', choices=['core','literature','all'], default='all')
    args = p.parse_args()
    plan = json.loads((args.run_dir/'resolved_config.json').read_text())
    cfg = dict(plan, seed=args.seed)
    cases = [c for c in cfg['cases'] if args.suite == 'all' or c['suite'] == args.suite]
    directory = args.run_dir/'results'/args.farm/f'seed_{args.seed}'
    directory.mkdir(parents=True, exist_ok=True)
    todo = [case for case in cases if not verified_complete(directory/case['name'])]
    if not todo:
        print(f'SKIP verified {args.farm} seed={args.seed} suite={args.suite}', flush=True)
        return
    configure(cfg['seed'], cfg['threads'])
    data, metadata = prepare_partitions(pd.read_csv(args.data_dir/f'{args.farm}_train.csv'),
                                        pd.read_csv(args.data_dir/f'{args.farm}_test.csv'), cfg)
    metadata['raw_public_features'] = [c for c in data.test_df if c not in
                                      {'Time','Wind Turbine Name','Active Power (kW)'}]
    complete, restored = CompletePanel(data, metadata), Panel(data, metadata)
    if not cfg['smoke'] and restored.coverage['used_rows'] != len(data.train_df):
        raise ValueError('Continuation must cover all supplied training rows')
    atomic_save(directory/'preprocessing.pt', metadata)
    atomic_json(directory/'data_protocol.json', dict(complete=complete.coverage, restored=restored.coverage,
        shared_channels=metadata['visible_cols'], full_teacher_channels=metadata['full_cols'],
        core3=cfg['core3_raw'], training='all train CSV; test labels not read',
        scale_fit='train complete windows only; fixed during continuation'))
    sources = {case['source'] for case in todo if case['source'] is not None}
    teachers, panels = {}, {}
    for source in sorted(sources):
        base = TeacherSourcePanel(complete, metadata, source, cfg['core3_raw'])
        adaptation = TeacherSourcePanel(restored, metadata, source, cfg['core3_raw'])
        panels[source] = base, adaptation
        teacher = make_model(metadata, cfg, teacher=True)
        location = directory/'teachers'/source
        if verified_complete(location):
            teacher.load_state_dict(torch.load(location/'fit/last.pt', map_location='cpu', weights_only=False)['model'])
        else:
            print(f'TEACHER {args.farm} seed={args.seed} source={source}', flush=True)
            teacher, _, _ = fit_stage(teacher, base, cfg, location/'fit',
                                      cfg['teacher_epochs'], cfg['lr'], is_teacher=True)
            mark_complete(location)
        teachers[source] = teacher.eval().requires_grad_(False)
    for case in todo:
        location = directory/case['name']
        teacher = teachers.get(case['source'])
        base, adaptation = panels.get(case['source'], (complete, restored))
        print(f'RUN {args.farm} seed={args.seed} {case["name"]}', flush=True)
        student = make_model(metadata, cfg, attention=case['attention'])
        student, averaged, _ = fit_transfer(student, base, cfg, location/'base', cfg['student_epochs'],
            cfg['lr'], teacher, case['loss'], average_last=cfg['average_last'])
        student.load_state_dict(averaged)
        probe_cfg = dict(cfg, target_scale=metadata['target_scale'])
        for stage in cfg['prediction_stages']:
            if stage == 'adapted':
                student, _, _ = fit_transfer(student, adaptation, cfg, location/'adaptation',
                    cfg['adaptation_epochs'], cfg['adaptation_lr'], teacher, case['loss'])
            evaluate(data, metadata, None, student, cfg, location, stage)
            atomic_json(location/f'{stage}_train_probes.json', probe(student, teacher, adaptation,
                        probe_cfg, case['loss']))
        export_model(student, metadata, cfg, location/'model.pt', case['attention'])
        atomic_json(location/'case.json', case)
        mark_complete(location)
        print(f'PREDICTED {args.farm} seed={args.seed} {case["name"]}; labels not read', flush=True)


if __name__ == '__main__':
    main()
