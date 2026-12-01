"""Capacity-matched input-source controls and controlled literature adaptations.

Gong et al. (2023), JRSE 15 053306, eqs. 9-10: teacher-bounded truth loss.
Tian & Gai (2025), AEI 68 103582, eqs. 30-33: time/frequency transfer.
We hold our supervised loss and regime KL fixed, so these are loss adaptations,
not reproductions of the publications' full models or optimization protocols.
"""
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from src.masked_transfer import masked_mean, masked_transfer_objective


class TeacherSourcePanel(torch.utils.data.Dataset):
    """Same width/rows/masks, different nonzero Teacher channels; x is untouched.

    Shared channels always come from x, including their original normalization.
    Exclusive channels retain the full-input train-only normalization. All source
    comparisons use the full-input availability mask, not source-dependent rows.
    """
    def __init__(self, panel, metadata, source, core3):
        if source not in {'shared', 'core3', 'all'}:
            raise ValueError(f'Unknown Teacher source: {source}')
        self.panel = panel
        full, shared = metadata['full_cols'], metadata['visible_cols']
        self.width = len(full)
        self.shared_positions = [full.index(c) for c in shared]
        if any(c not in full or c in shared for c in core3):
            raise ValueError('Core3 must be present and exclusive in this farm')
        # The archived engineer_features adds no transforms of these three inputs.
        exclusive = [c for c in full if c not in shared]
        selected = exclusive if source == 'all' else core3 if source == 'core3' else []
        self.selected_positions = [full.index(c) for c in selected]
        self.coverage = dict(panel.coverage, teacher_source=source,
            selected_exclusive_channels=selected, teacher_width=self.width,
            source_mask='identical full-input availability for every source')

    def __len__(self):
        return len(self.panel)

    def __getitem__(self, index):
        batch = dict(self.panel[index])
        z = batch['x'].new_zeros((*batch['x'].shape[:-1], self.width))
        z[..., self.shared_positions] = batch['x']
        z[..., self.selected_positions] = batch['z'][..., self.selected_positions]
        batch['z'] = z
        return batch


def frequency_distance(student, teacher, valid):
    """Complex L1 rFFT distance along chronological horizon, shape [B,H,N].

    Only fully observed turbine windows contribute. Incomplete sequences are
    excluded before FFT, preventing missing-label zero filling from creating
    spurious frequencies. Orthonormal FFT fixes scaling across horizon lengths.
    """
    if student.ndim != 3 or student.shape != teacher.shape or valid.shape != student.shape:
        raise ValueError('Frequency inputs must have identical [batch,time,turbine] shapes')
    eligible = valid.all(dim=1)
    s = student.transpose(1, 2)[eligible]
    t = teacher.detach().transpose(1, 2)[eligible]
    if not eligible.any():
        return student.masked_fill(~valid, 0).sum() * 0, eligible.float().mean()
    distance = (torch.fft.rfft(s, dim=-1, norm='ortho') -
                torch.fft.rfft(t, dim=-1, norm='ortho')).abs().mean()
    return distance, eligible.float().mean()


def transfer_objective(student, batch, cfg, teacher=None, method='soft'):
    args = SimpleNamespace(**cfg)
    if method == 'direct':
        if teacher is not None:
            raise ValueError('Direct must not receive a Teacher')
        return masked_transfer_objective(student, batch, args)
    if teacher is None:
        raise ValueError('Transfer requires a frozen Teacher')
    loss, terms = masked_transfer_objective(student, batch, args, teacher)
    if method == 'soft':
        return loss, terms
    terms = {k: v for k, v in terms.items() if k != 'power_kd'}
    s, t, y = student['pred'], teacher['pred'].detach(), batch['y']
    valid = batch['observed'].bool() & torch.isfinite(y) & batch['teacher_observed'].bool()
    s, t, y = [value.masked_fill(~valid, 0.) for value in (s, t, y)]
    if method == 'bounded':
        # Printed Gong condition: ||S-y||² + margin > ||T-y||².
        # Teacher selects a real-label MSE term, not an imitation-of-Teacher term.
        active = valid & ((s.detach()-y).square()+cfg['bounded_margin'] > (t-y).square())
        terms['bounded_truth'] = cfg['distill_weight'] * masked_mean(
            (s-y).square().masked_fill(~active, 0), valid)
    elif method in {'time_mae', 'time_frequency'}:
        terms['time_mae'] = cfg['distill_weight'] * masked_mean((s-t).abs(), valid)
        if method == 'time_frequency':
            frequency, _ = frequency_distance(s, t, valid)
            terms['frequency'] = cfg['frequency_weight'] * frequency
    else:
        raise ValueError(f'Unknown transfer loss: {method}')
    return sum(terms.values()), terms


def summarize_metrics(frame, plan):
    """Pool farms by row count within seed, then report paired seed differences."""
    import numpy as np
    import pandas as pd
    if frame.duplicated(['farm', 'seed', 'case', 'stage']).any():
        raise ValueError('Duplicate metric cell')
    pooled = []
    for (seed, case, stage), part in frame.groupby(['seed', 'case', 'stage']):
        if set(part.farm) != set(plan['farms']):
            continue
        n = part.rows.to_numpy(float)
        pooled.append(dict(farm='combined', seed=seed, case=case, stage=stage,
            rows=int(n.sum()), rmse_kw=float(np.sqrt(np.average(part.rmse_kw**2, weights=n))),
            mae_kw=float(np.average(part.mae_kw, weights=n)),
            bias_kw=float(np.average(part.bias_kw, weights=n))))
    all_metrics = pd.concat([frame, pd.DataFrame(pooled)], ignore_index=True)
    pairs = []
    for (farm, seed, stage), part in all_metrics.groupby(['farm', 'seed', 'stage']):
        scores = part.set_index('case')
        for name, left, right in plan['contrasts']:
            if left in scores.index and right in scores.index:
                pairs.append(dict(farm=farm, seed=seed, stage=stage, contrast=name,
                    reference=left, candidate=right,
                    rmse_gain_kw=float(scores.loc[left, 'rmse_kw']-scores.loc[right, 'rmse_kw']),
                    mae_gain_kw=float(scores.loc[left, 'mae_kw']-scores.loc[right, 'mae_kw'])))
        keys = ['direct_attention_off', 'direct_attention_on',
                'soft_core3_attention_off', 'soft_core3_attention_on']
        if all(k in scores.index for k in keys):
            a, b, c, d = [scores.loc[k] for k in keys]
            pairs.append(dict(farm=farm, seed=seed, stage=stage,
                contrast='kd_attention_interaction', reference='KD gain off', candidate='KD gain on',
                rmse_gain_kw=float((b.rmse_kw-d.rmse_kw)-(a.rmse_kw-c.rmse_kw)),
                mae_gain_kw=float((b.mae_kw-d.mae_kw)-(a.mae_kw-c.mae_kw))))
    return all_metrics, pd.DataFrame(pairs)
