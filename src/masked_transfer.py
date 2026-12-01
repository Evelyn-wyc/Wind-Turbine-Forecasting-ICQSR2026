"""Mask-aware extension of the competition backbone for incomplete farm panels.

The input channels and parameters are unchanged, so archived weights can be loaded.
Missing turbine rows are removed from temporal hidden states and attention keys.
Labels and distillation targets must be masked separately by the caller.
"""
import torch
from .study.model import PowerNetwork


class MaskedPowerNetwork(PowerNetwork):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._observed = None
        self.input_proj.register_forward_hook(self._mask_projection)
        for block in self.tcn:
            block.register_forward_hook(self._mask_temporal)
        self.farm_attention.register_forward_pre_hook(self._mask_keys, with_kwargs=True)
        self.farm_attention.register_forward_hook(self._mask_attention)

    def _mask_projection(self, module, inputs, output):
        if self._observed is None:
            return output
        return output.masked_fill(~self._observed.unsqueeze(-1), 0.)

    def _mask_temporal(self, module, inputs, output):
        if self._observed is None:
            return output
        # TCN operates on [batch*turbine, hidden, time].
        mask = self._observed.permute(0, 2, 1).reshape(-1, 1, self._observed.shape[1])
        return output.masked_fill(~mask, 0.)

    def _mask_keys(self, module, args, kwargs):
        if self._observed is None:
            return args, kwargs
        valid = self._observed.reshape(-1, self.num_turbines)
        # One zero sentinel prevents softmax over all -inf; its output is zeroed below.
        padding = ~valid.clone()
        padding[~valid.any(-1), 0] = False
        return args, dict(kwargs, key_padding_mask=padding)

    def _mask_attention(self, module, inputs, output):
        if self._observed is None:
            return output
        attended, weights = output
        valid = self._observed.reshape(-1, self.num_turbines)
        attended = attended.masked_fill(~valid.unsqueeze(-1), 0.)
        return attended, weights

    def forward(self, x, turbine_ids, status_ids, wind_raw, observed=None):
        if observed is not None:
            if observed.shape != x.shape[:-1]:
                raise ValueError('observed must have shape [batch, time, turbine]')
            observed = observed.bool()
            # A fully observed panel uses the original arithmetic, including attention.
            if bool(observed.all()):
                observed = None
        self._observed = observed
        try:
            if observed is not None:
                x = x.masked_fill(~observed.unsqueeze(-1), 0.)
                status_ids = status_ids.masked_fill(~observed, 0)
                wind_raw = wind_raw.masked_fill(~observed, 0.)
            return super().forward(x, turbine_ids, status_ids, wind_raw)
        finally:
            self._observed = None


def masked_mean(values, mask):
    """Average observed terms; unobserved NaNs cannot enter the loss."""
    mask = mask.bool()
    return values.masked_fill(~mask, 0.).sum() / mask.sum().clamp_min(1)


def masked_transfer_objective(student, batch, args, teacher=None):
    """Original loss weights, evaluated only where measurements exist."""
    from torch.nn import functional as F
    pred = student['pred']
    valid = batch['observed'].bool() & torch.isfinite(batch['y'])
    # Clean BEFORE arithmetic so NaN targets have zero gradients when masked.
    target = batch['y'].masked_fill(~valid, 0.)
    supervised = args.smooth_l1_weight * masked_mean(F.smooth_l1_loss(pred, target, reduction='none'), valid)
    supervised = supervised + args.mse_weight * masked_mean((pred - target).square(), valid)
    consecutive = valid[:, 1:] & valid[:, :-1]
    smooth = masked_mean((pred[:, 1:] - pred[:, :-1]).abs(), consecutive)
    terms = dict(supervised=supervised, smoothness=args.smooth_weight * smooth)
    if teacher is not None:
        transfer_valid = valid & batch.get('teacher_observed', valid).bool()
        teacher_pred = teacher['pred'].detach().masked_fill(~transfer_valid, 0.)
        terms['power_kd'] = args.distill_weight * masked_mean(
            F.smooth_l1_loss(pred, teacher_pred, reduction='none'), transfer_valid)
        teacher_logits = teacher['regime_logits'].detach().masked_fill(~transfer_valid.unsqueeze(-1), 0.)
        kl = F.kl_div(F.log_softmax(student['regime_logits'], dim=-1),
                      F.softmax(teacher_logits, dim=-1), reduction='none').sum(-1)
        terms['regime_kd'] = args.regime_weight * masked_mean(kl, transfer_valid)
    return sum(terms.values()), terms
