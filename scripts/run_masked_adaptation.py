"""Single-seed, fixed-budget adaptation of archived KD+attention to incomplete panels.

Exploratory candidate: start from the predeclared last-five weight average, retain
the original frozen privileged Teacher, use five epochs at lr=1e-4. This is not
a from-scratch Direct/KD causal ablation. No test labels are read until fitting ends.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src/competition_original'))
import model as archived
from config import FARMS, STATUS_COL, TIME_COL, TARGET_COL, status_to_index
from data import prepare_farm_data, fit_scaler
from src.masked_transfer import MaskedPowerNetwork, masked_transfer_objective
from src.competition_data import read_and_verify_test_truth
from validation import flatten_prediction_to_rows


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))


class Panel(Dataset):
    def __init__(self, data, metadata):
        self.horizon = metadata['config']['horizon']
        df = data.train_df
        times = pd.date_range(df[TIME_COL].min(), df[TIME_COL].max(), freq='10min')
        turbines = data.turbines
        ti = times.get_indexer(df[TIME_COL])
        ni = pd.Index(turbines).get_indexer(df['Wind Turbine Name'])
        assert (ti >= 0).all() and (ni >= 0).all()
        assert not df.duplicated(['Wind Turbine Name', TIME_COL]).any()
        shape = (len(times), len(turbines))
        self.observed = np.zeros(shape, dtype=bool)
        self.teacher_observed = np.zeros(shape, dtype=bool)
        self.y = np.zeros(shape, dtype='float32')
        target = df[TARGET_COL].to_numpy('float32')
        public_raw = [c for c in data.test_df if c not in ['Wind Turbine Name', TIME_COL, TARGET_COL]]
        public_valid = np.isfinite(df[public_raw].to_numpy(float)).all(-1)
        full_raw = [c for c in df if c not in ['Wind Turbine Name', TIME_COL, TARGET_COL]]
        full_valid = np.isfinite(df[full_raw].to_numpy(float)).all(-1)
        self.observed[ti, ni] = np.isfinite(target) & public_valid
        self.teacher_observed[ti, ni] = np.isfinite(target) & full_valid
        self.y[ti, ni] = np.nan_to_num(target) / data.target_scale
        self.status = np.zeros(shape, dtype='int64')
        self.status[ti, ni] = status_to_index(df[STATUS_COL].to_numpy())
        self.wind = np.zeros(shape, dtype='float32')
        self.wind[ti, ni] = df['30-Second Average Wind Speed (m/s)'].to_numpy('float32')
        self.x = np.zeros((*shape, len(data.visible_cols)), dtype='float32')
        self.z = np.zeros((*shape, len(data.full_cols)), dtype='float32')
        self.x[ti, ni] = ((data.visible_feature_df.to_numpy('float32') - metadata['scaler']['mean']) / metadata['scaler']['std'])
        full_scaler = fit_scaler(data.train_pack.x_full, metadata['starts'], self.horizon)
        self.z[ti, ni] = full_scaler.transform(data.full_feature_df.to_numpy('float32'))
        self.full_scaler = vars(full_scaler)
        # Calendar-spaced windows preserve the archived number of optimizer steps.
        # No wind, target, or test score determines their locations.
        self.starts = np.unique(np.rint(np.linspace(0, len(times) - self.horizon,
                                                    len(metadata['starts']))).astype(int))
        coverage = np.zeros(len(times), dtype=bool)
        for start in self.starts:
            coverage[start:start + self.horizon] = True
        self.coverage = dict(original_windows=len(metadata['starts']), windows=len(self.starts),
            calendar_timestamps=len(times), available_rows=len(df),
            used_rows=int(self.observed[coverage].sum()),
            teacher_guided_rows=int(self.teacher_observed[coverage].sum()),
            first_time=str(times[0]), last_time=str(times[-1]),
            covered_timestamps=int(coverage.sum()),
            window_sampling='equally spaced calendar starts, archived window count, no target selection')

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, item):
        start = self.starts[item]
        sl = slice(start, start + self.horizon)
        return {key: torch.from_numpy(getattr(self, key)[sl])
                for key in ['x', 'z', 'y', 'status', 'wind', 'observed', 'teacher_observed']}


class CompletePanel(Dataset):
    """Same continuation budget on the archived complete training windows."""
    def __init__(self, data, metadata):
        horizon = metadata['config']['horizon']
        scaler = archived.Standardizer(**metadata['scaler'])
        full_scaler = fit_scaler(data.train_pack.x_full, metadata['starts'], horizon)
        self.dataset = archived.DistillWindowDataset(data.train_pack, metadata['starts'],
                                                    horizon, scaler, full_scaler, data.target_scale)
        coverage = np.zeros(len(data.train_pack.times), dtype=bool)
        for start in metadata['starts']:
            coverage[start:start+horizon] = True
        self.coverage = dict(windows=len(self.dataset), available_rows=len(data.train_df),
                            used_rows=int(coverage.sum()*len(data.turbines)),
                            window_sampling='archived complete contiguous windows')

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        old = self.dataset[item]
        return dict(x=old['x_visible'], z=old['x_full'], y=old['y'], status=old['status'],
                    wind=old['wind'], observed=torch.isfinite(old['y']),
                    teacher_observed=torch.isfinite(old['y']))


def network(metadata, full=False):
    cfg = metadata['config']
    kw = {k: cfg[k] for k in ['hidden_size', 'turbine_emb_dim', 'status_emb_dim', 'num_regimes',
                              'gate_floor', 'calib_scale_range', 'calib_bias_range', 'residual_range']}
    return MaskedPowerNetwork(num_features=len(metadata['full_cols' if full else 'visible_cols']),
        num_turbines=len(metadata['turbines']), use_bias_head=cfg['bias_head'], attention=True, **kw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--farm', choices=['all', 'WF1', 'WF2'], default='all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--panel', choices=['restored', 'complete'], default='restored')
    args = parser.parse_args()
    if args.seed != 42:
        raise ValueError('This local exploratory protocol fixes seed 42')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    source_paths = [Path(__file__), ROOT / 'src/masked_transfer.py', ROOT / 'src/study/model.py']
    source_paths += list((ROOT / 'src/competition_original').glob('*.py'))
    source_paths += [ROOT / 'src/competition_data.py', ROOT / 'src/study/config.py']
    hashes = {}
    for p in source_paths:
        dest = out / 'source' / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        hashes[str(p.relative_to(ROOT))] = sha256(p)
    protocol = dict(seed=42, epochs=5, lr=1e-4, teacher='frozen original full-input Teacher10',
        panel=args.panel,
        student_start='fixed original epochs16-20 parameter average',
        evaluation='exploratory official test, no model selection or calibration',
        optimizer_steps='five epochs, each with same window count as archived full train',
        source_sha256=hashes, torch=torch.__version__, threads=torch.get_num_threads(),
        reference_run=str(args.reference_run.resolve()))
    write_json(out / 'protocol.json', protocol)
    rows = []
    for farm in (['WF1', 'WF2'] if args.farm == 'all' else [args.farm]):
        began = time.time()
        archived.seed_everything(42, deterministic=True)
        farm_out = out / farm
        farm_out.mkdir()
        path = args.reference_run / farm / 'models_final.pt'
        start_path = args.reference_run / farm / 'model_swa_last5.pt'
        metadata = torch.load(path, map_location='cpu', weights_only=False)
        start = torch.load(start_path, map_location='cpu', weights_only=False)
        cfg = SimpleNamespace(**metadata['config'])
        cfg.data_dir = str(ROOT / 'data/raw/competition')
        data = prepare_farm_data(farm, FARMS[farm], cfg)
        assert data.visible_cols == metadata['visible_cols']
        assert data.full_cols == metadata['full_cols'] and data.turbines == metadata['turbines']
        assert data.target_scale == metadata['target_scale']
        panel = Panel(data, metadata) if args.panel == 'restored' else CompletePanel(data, metadata)
        write_json(farm_out / 'coverage.json', panel.coverage)
        write_json(farm_out / 'inputs.json', dict(
            reference_sha256=sha256(path), initialization_sha256=sha256(start_path),
            data_sha256={p.name:sha256(p) for p in (ROOT / 'data/raw/competition').iterdir() if p.is_file()}))
        teacher = network(metadata, full=True)
        teacher.load_state_dict(metadata['teacher'])
        teacher.eval().requires_grad_(False)
        student = network(metadata)
        student.load_state_dict(start['student'])
        optimizer = torch.optim.AdamW(student.parameters(), lr=protocol['lr'], weight_decay=cfg.weight_decay)
        generator = torch.Generator().manual_seed(42)
        loader = DataLoader(panel, batch_size=cfg.batch_size, shuffle=True, generator=generator)
        ids = torch.arange(len(data.turbines))
        history = []
        print(f'RUN {farm} {panel.coverage}', flush=True)
        for epoch in range(1, protocol['epochs'] + 1):
            student.train()
            loss_sum, count, optimizer_steps = 0., 0, 0
            for batch in loader:
                if not batch['observed'].any():
                    continue
                with torch.no_grad():
                    t = teacher(batch['z'], ids, batch['status'], batch['wind'], batch['teacher_observed'])
                s = student(batch['x'], ids, batch['status'], batch['wind'], batch['observed'])
                loss, terms = masked_transfer_objective(s, batch, cfg, t)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite masked adaptation loss')
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
                optimizer.step()
                optimizer_steps += 1
                n = int(batch['observed'].sum())
                loss_sum += float(loss.detach()) * n
                count += n
            history.append(dict(epoch=epoch, loss=loss_sum / count, observed_occurrences=count,
                                optimizer_steps=optimizer_steps,
                                elapsed_seconds=time.time() - began))
            pd.DataFrame(history).to_csv(farm_out / 'history.csv', index=False)
            torch.save(dict(student=student.state_dict(), optimizer=optimizer.state_dict(),
                epoch=epoch, torch_rng=torch.get_rng_state(), loader_rng=generator.get_state()),
                farm_out / 'last.pt')
            print(f'{farm} epoch={epoch}/5 loss={loss_sum/count:.6f} seconds={time.time()-began:.1f}', flush=True)
        # Prediction must be computed before opening official labels.
        student.eval()
        scaler = archived.Standardizer(**metadata['scaler'])
        pred = archived.predict_test(data, student, scaler, cfg, torch.device('cpu'))
        pred[data.test_pack.status_idx != status_to_index(8)] = 0.
        flat = flatten_prediction_to_rows(data.test_pack, pred, data.test_template_df)
        frame = data.test_template_df.copy(); frame[TARGET_COL] = flat
        frame.to_csv(farm_out / 'predictions.csv', index=False)
        torch.save(dict(student=student.state_dict(), **{k: metadata[k] for k in
            ['scaler', 'config', 'visible_cols', 'full_cols', 'turbines', 'target_scale']},
            adaptation_protocol=protocol), farm_out / 'model.pt')
        truth = read_and_verify_test_truth(ROOT / 'data/raw/competition' / f'ICQSR2026_{farm}_test.xlsx', data.test_df)
        e = flat.astype(float) - truth.astype(float)
        assert np.isfinite(e).all()
        method = 'masked_adaptation_fixed5' if args.panel == 'restored' else 'complete_panel_adaptation_fixed5'
        row = dict(farm=farm, method=method, seed=42, rows=len(e),
            rmse_kw=float(np.sqrt(np.mean(e**2))), mae_kw=float(abs(e).mean()), bias_kw=float(e.mean()),
            seconds=time.time()-began)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
        print(f'TEST {row}', flush=True)
        del panel, data, student, teacher, metadata, start, loader, optimizer
    write_json(out / 'complete.json', dict(success=True, metrics=rows))


if __name__ == '__main__':
    main()
