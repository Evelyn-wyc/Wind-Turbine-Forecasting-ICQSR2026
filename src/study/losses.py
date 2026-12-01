"""Separate output KD, projected-feature KD and privileged auxiliary supervision."""
import torch
from torch import nn
from torch.nn import functional as F


def regimes(y):
    return (y > .02).long() + (y > .25).long() + (y > .80).long()


def supervised(pred, target, cfg):
    loss = cfg['smooth_l1_weight'] * F.smooth_l1_loss(pred, target)
    return loss + cfg['mse_weight'] * F.mse_loss(pred, target)


def temporal(pred):
    return (pred[:, 1:] - pred[:, :-1]).abs().mean() if pred.shape[1] > 1 else pred.new_zeros(())


class Auxiliary(nn.Module):
    def __init__(self, method, hidden):
        super().__init__()
        self.method = method
        if method == 'feature':
            self.head = nn.Linear(hidden, hidden)
            nn.init.eye_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        elif method == 'reconstruction':
            self.head = nn.Linear(hidden, 3)
        else:
            self.head = nn.Identity()


def objective(out, batch, cfg, method, auxiliary, teacher_out=None):
    terms = {'supervised': supervised(out['pred'], batch['y'], cfg),
             'smoothness': cfg['smooth_weight'] * temporal(out['pred'])}
    if method == 'teacher':
        terms['regime_ce'] = cfg['regime_weight'] * F.cross_entropy(
            out['regime_logits'].reshape(-1, 4), regimes(batch['y']).reshape(-1))
    elif method == 'soft':
        if teacher_out is None:
            raise ValueError('Soft requires frozen Teacher output')
        terms['power_kd'] = cfg['distill_weight'] * F.smooth_l1_loss(out['pred'], teacher_out['pred'].detach())
        terms['regime_kd'] = cfg['regime_weight'] * F.kl_div(
            F.log_softmax(out['regime_logits'], dim=-1),
            F.softmax(teacher_out['regime_logits'].detach(), dim=-1), reduction='none').sum(-1).mean()
    elif method == 'feature':
        if teacher_out is None:
            raise ValueError('Feature KD requires frozen Teacher representation')
        hs = auxiliary.head(out['representation'])
        ht = teacher_out['representation'].detach()
        terms['feature_kd'] = cfg['feature_weight'] * F.mse_loss(
            F.layer_norm(hs, (hs.shape[-1],)), F.layer_norm(ht, (ht.shape[-1],)))
    elif method == 'reconstruction':
        predicted = auxiliary.head(out['representation'])
        valid = batch['z_valid'].bool()
        if valid.any():
            terms['reconstruction'] = cfg['reconstruction_weight'] * F.smooth_l1_loss(
                predicted[valid], batch['z'][valid])
        else:
            terms['reconstruction'] = predicted.sum() * 0.
    elif method != 'direct':
        raise ValueError(method)
    return sum(terms.values()), terms
