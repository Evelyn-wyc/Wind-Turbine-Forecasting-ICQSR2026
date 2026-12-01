"""Public-input deployment network with a controlled cross-turbine residual."""
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .config import NUM_STATUS_CODES


def wind_bin_ids(wind_raw, bins):
    edges = torch.tensor([0.20, 0.35, 0.50], device=wind_raw.device)
    if bins != 4:
        edges = torch.linspace(0., 1., bins + 1, device=wind_raw.device)[1:-1]
    return torch.bucketize(wind_raw.contiguous(), edges).long()


def gather_turbine_bin_table(table, bin_ids):
    expanded = table.t().unsqueeze(0).unsqueeze(0).expand(bin_ids.shape[0], bin_ids.shape[1], -1, -1)
    return expanded.gather(2, bin_ids.unsqueeze(2)).squeeze(2)

class TCNBlock(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size, kernel_size, padding=padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_size, hidden_size, kernel_size, padding=padding),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: Any) -> Any:
        residual = x
        y = self.net(x)
        y = y + residual
        return self.norm(y.transpose(1, 2)).transpose(1, 2)


class PowerNetwork(nn.Module):
    def __init__(
        self,
        num_features: int,
        num_turbines: int,
        hidden_size: int,
        turbine_emb_dim: int,
        status_emb_dim: int,
        num_regimes: int,
        calibration_bins: int = 4,
        gate_floor: float = 0.0,
        calib_scale_range: float = 0.25,
        calib_bias_range: float = 0.05,
        residual_range: float = 0.10,
        use_bias_head: bool = True,
        attention: bool = True,
    ) -> None:
        super().__init__()
        self.attention = attention
        self.num_features = num_features
        self.num_turbines = num_turbines
        self.calibration_bins = calibration_bins
        self.gate_floor = gate_floor
        self.calib_scale_range = calib_scale_range
        self.calib_bias_range = calib_bias_range
        self.residual_range = residual_range
        self.use_bias_head = use_bias_head
        self.turbine_emb = nn.Embedding(num_turbines, turbine_emb_dim)
        self.status_emb = nn.Embedding(NUM_STATUS_CODES, status_emb_dim)
        in_dim = num_features + turbine_emb_dim + status_emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
        )
        self.tcn = nn.Sequential(
            TCNBlock(hidden_size),
            TCNBlock(hidden_size),
        )
        self.farm_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=max(1, min(4, hidden_size // 16)),
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.power_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(hidden_size + status_emb_dim, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.residual_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.regime_head = nn.Linear(hidden_size, num_regimes)
        self.calib_scale = nn.Embedding(num_turbines, calibration_bins)
        self.calib_bias = nn.Embedding(num_turbines, calibration_bins)
        if self.use_bias_head:
            self.turbine_bias = nn.Embedding(num_turbines, 1)
            self.global_bias = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("global_bias", torch.zeros(1))
        nn.init.zeros_(self.calib_scale.weight)
        nn.init.zeros_(self.calib_bias.weight)
        if self.use_bias_head:
            nn.init.zeros_(self.turbine_bias.weight)

    def forward(
        self,
        x: Any,
        turbine_ids: Any,
        status_ids: Any,
        wind_raw: Any,
    ) -> dict[str, Any]:
        batch, horizon, num_turbines, _ = x.shape
        turbine_emb = self.turbine_emb(turbine_ids)
        turbine_emb = turbine_emb.view(1, 1, num_turbines, -1).expand(
            batch, horizon, num_turbines, -1
        )
        status_emb = self.status_emb(status_ids.clamp(0, NUM_STATUS_CODES - 1))
        h = torch.cat([x, turbine_emb, status_emb], dim=-1)
        h = self.input_proj(h)

        h_tcn = h.permute(0, 2, 3, 1).reshape(
            batch * num_turbines, h.shape[-1], horizon
        )
        h_tcn = self.tcn(h_tcn)
        h = h_tcn.reshape(batch, num_turbines, h.shape[-1], horizon).permute(
            0, 3, 1, 2
        )

        h_attn = h.reshape(batch * horizon, num_turbines, h.shape[-1])
        if self.attention:
            attended, _ = self.farm_attention(h_attn, h_attn, h_attn, need_weights=False)
        else:
            attended = torch.zeros_like(h_attn)
        h = self.attn_norm(h_attn + attended).reshape(
            batch, horizon, num_turbines, h.shape[-1]
        )

        potential = F.softplus(self.power_head(h)).squeeze(-1)
        gate_raw = torch.sigmoid(self.gate_head(torch.cat([h, status_emb], dim=-1))).squeeze(-1)
        gate = self.gate_floor + (1.0 - self.gate_floor) * gate_raw
        residual = self.residual_range * torch.tanh(self.residual_head(h)).squeeze(-1)
        regime_logits = self.regime_head(h)

        wind_bins = wind_bin_ids(wind_raw, bins=self.calibration_bins)
        scale_table = 1.0 + self.calib_scale_range * torch.tanh(self.calib_scale(turbine_ids))
        bias_table = self.calib_bias_range * torch.tanh(self.calib_bias(turbine_ids))
        scale = gather_turbine_bin_table(scale_table, wind_bins)
        bias = gather_turbine_bin_table(bias_table, wind_bins)
        if self.use_bias_head:
            turbine_bias = self.turbine_bias(turbine_ids).view(1, 1, num_turbines)
        else:
            turbine_bias = 0.0

        calibrated = scale * potential + bias
        pred = gate * calibrated + residual + turbine_bias + self.global_bias
        return {
            "representation": h,
            "pred": pred,
            "gate": gate,
            "potential": potential,
            "regime_logits": regime_logits,
        }
