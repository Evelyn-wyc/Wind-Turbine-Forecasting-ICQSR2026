"""Paired training with epoch-level resumable checkpoints and independent deployment exports."""
import copy
import json
from pathlib import Path
import time
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from .dataset import Windows, teacher_input
from .losses import Auxiliary, objective
from .model import PowerNetwork
from .runtime import configure, rng_state, restore_rng, atomic_save, atomic_json, parameter_hash, sha256


def cases():
    result = []
    for attention in [False, True]:
        for method in ['direct', 'soft', 'feature', 'reconstruction']:
            source = 'privileged' if method in ['soft', 'feature'] else None
            result.append({'name': f'{method}_attention_{"on" if attention else "off"}',
                           'method': method, 'attention': attention, 'teacher_source': source})
    for method in ['soft', 'feature']:
        result.append({'name': f'{method}_public_teacher_attention_on', 'method': method,
                       'attention': True, 'teacher_source': 'public'})
    return result


def architecture(bundle, cfg, teacher=False, attention=True):
    return dict(num_features=bundle.x.shape[-1] + (3 if teacher else 0),
                num_turbines=len(bundle.prepared.turbines), hidden_size=cfg['hidden_size'],
                turbine_emb_dim=cfg['turbine_emb_dim'], status_emb_dim=cfg['status_emb_dim'],
                num_regimes=4, attention=attention, gate_floor=cfg['gate_floor'],
                calib_scale_range=cfg['calib_scale_range'], calib_bias_range=cfg['calib_bias_range'],
                residual_range=cfg['residual_range'], use_bias_head=True)


def train_model(bundle, cfg, seed, device, directory, method, attention=True,
                teacher=None, teacher_source=None, stop_after_epoch=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    is_teacher = method == 'teacher'
    epochs = cfg['teacher_epochs'] if is_teacher else cfg['student_epochs']
    init_seed = seed + (501 if is_teacher else 1501)
    configure(init_seed, cfg['threads'])
    arch = architecture(bundle, cfg, is_teacher, attention)
    model = PowerNetwork(**arch).to(device)
    initial_hash = parameter_hash(model)
    # Auxiliary creation must not shift backbone dropout RNG relative to Direct.
    auxiliary = Auxiliary(method, cfg['hidden_size']).to(device)
    params = list(model.parameters()) + list(auxiliary.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    privileged = method == 'reconstruction' or teacher_source == 'privileged'
    dataset = Windows(bundle, cfg['horizon'], privileged)
    generator = torch.Generator().manual_seed(seed + (1001 if is_teacher else 2001))
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True,
                        generator=generator, num_workers=0, drop_last=False)
    ids = torch.arange(len(bundle.prepared.turbines), device=device)
    if teacher is not None:
        teacher.eval()
        teacher.requires_grad_(False)
    identity = {'cfg': cfg, 'seed': seed, 'method': method, 'teacher_source': teacher_source,
                'architecture': arch, 'initial_parameter_sha256': initial_hash,
                'teacher_parameter_sha256': parameter_hash(teacher) if teacher is not None else None,
                'initialization_seed': init_seed, 'shuffle_seed': seed + (1001 if is_teacher else 2001),
                'training_rng_seed': seed + (2501 if is_teacher else 3501)}
    checkpoint = directory / 'last.pt'
    history, start_epoch = [], 0
    configure(identity['training_rng_seed'], cfg['threads'])
    if checkpoint.exists():
        # Only checkpoints produced by this trusted run are accepted.
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if saved['identity'] != identity:
            raise ValueError(f'Checkpoint/config mismatch: {checkpoint}')
        model.load_state_dict(saved['model'])
        auxiliary.load_state_dict(saved['auxiliary'])
        optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['loader_rng'].cpu())
        restore_rng(saved['rng'])
        history, start_epoch = saved['history'], saved['epoch']
        print(f'RESUME {directory.name} epoch={start_epoch}/{epochs}', flush=True)
    atomic_json(directory / 'config.json', identity)
    for epoch in range(start_epoch, epochs):
        began = time.monotonic()
        model.train()
        auxiliary.train()
        totals, count = {}, 0
        for cpu_batch in loader:
            batch = {k: v.to(device) for k, v in cpu_batch.items()}
            inputs = teacher_input(batch, teacher_source) if is_teacher else batch['x']
            out = model(inputs, ids, batch['status'], batch['wind'])
            teacher_out = None
            if method in ['soft', 'feature']:
                if teacher is None:
                    raise ValueError('Teacher missing')
                with torch.no_grad():
                    teacher_out = teacher(teacher_input(batch, teacher_source), ids, batch['status'], batch['wind'])
            loss, terms = objective(out, batch, cfg, method, auxiliary, teacher_out)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss in {directory}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg['gradient_clip'])
            optimizer.step()
            n = batch['y'].numel()
            count += n
            for key, value in dict(loss=loss, **terms).items():
                totals[key] = totals.get(key, 0.) + float(value.detach()) * n
        row = {'epoch': epoch + 1, 'seconds': time.monotonic() - began,
               **{k: v / count for k, v in totals.items()}}
        history.append(row)
        atomic_save(checkpoint, {'identity': identity, 'epoch': epoch + 1, 'model': model.state_dict(),
                    'auxiliary': auxiliary.state_dict(), 'optimizer': optimizer.state_dict(),
                    'loader_rng': generator.get_state(), 'rng': rng_state(), 'history': history})
        pd.DataFrame(history).to_csv(directory / 'history.csv', index=False)
        print(f'{directory.name} epoch={epoch+1}/{epochs} loss={row["loss"]:.6f} seconds={row["seconds"]:.1f}', flush=True)
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch and epoch + 1 < epochs:
            return model, False
    # Deployment export deliberately omits Teacher, auxiliary head and optimizer.
    export = {'architecture': arch, 'model': model.state_dict(), 'teacher': is_teacher,
              'x_scaler': bundle.x_scaler, 'z_scaler': bundle.z_scaler if is_teacher else None,
              'target_scale': bundle.prepared.target_scale,
              'public_features': bundle.prepared.visible_cols,
              'raw_public_features': [c for c in bundle.prepared.test_df.columns
                                      if c not in ['Wind Turbine Name', 'Time', 'Active Power (kW)']],
              'privileged_features': cfg['privileged_features'] if is_teacher else [],
              'turbines': bundle.prepared.turbines, 'hard_status_gate': cfg['hard_status_gate']}
    atomic_save(directory / 'model.pt', export)
    atomic_json(directory / 'complete.json', {'epochs': epochs, 'model_sha256': sha256(directory / 'model.pt')})
    model.eval()
    return model, True


def predict(bundle, model, device, hard_gate):
    model.eval()
    ids = torch.arange(len(bundle.prepared.turbines), device=device)
    status = torch.from_numpy(bundle.prepared.test_pack.status_idx).long().to(device).unsqueeze(0)
    wind = torch.from_numpy(bundle.prepared.test_pack.wind_raw).to(device).unsqueeze(0)
    x = torch.from_numpy(bundle.test_x).to(device).unsqueeze(0)
    with torch.no_grad():
        pred = model(x, ids, status, wind)['pred'][0].cpu().numpy() * bundle.prepared.target_scale
    if hard_gate:
        pred[bundle.prepared.test_pack.status_idx != 9] = 0.
    return pred
