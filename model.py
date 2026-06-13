from __future__ import annotations

import argparse
import os
import random
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from config import NUM_STATUS_CODES
from data import AlignedPack, FarmPreparedData, Standardizer, fit_scaler


class WindowDataset(Dataset):
    def __init__(
        self,
        pack: AlignedPack,
        feature_kind: str,
        starts: list[int],
        horizon: int,
        scaler: Standardizer,
        target_scale: float,
    ) -> None:
        self.pack = pack
        self.feature_kind = feature_kind
        self.starts = starts
        self.horizon = horizon
        self.scaler = scaler
        self.target_scale = target_scale

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        start = self.starts[idx]
        end = start + self.horizon
        x_source = self.pack.x_visible if self.feature_kind == "visible" else self.pack.x_full
        if x_source is None:
            raise RuntimeError(f"{self.feature_kind} features are not available.")
        x = self.scaler.transform(x_source[start:end])
        y = self.pack.y[start:end].astype("float32") / self.target_scale
        status = self.pack.status_idx[start:end].astype("int64")
        wind = self.pack.wind_raw[start:end].astype("float32")
        regime = regime_labels(y)
        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "status": torch.from_numpy(status),
            "wind": torch.from_numpy(wind),
            "regime": torch.from_numpy(regime),
        }


class DistillWindowDataset(Dataset):
    def __init__(
        self,
        pack: AlignedPack,
        starts: list[int],
        horizon: int,
        visible_scaler: Standardizer,
        full_scaler: Standardizer,
        target_scale: float,
    ) -> None:
        self.pack = pack
        self.starts = starts
        self.horizon = horizon
        self.visible_scaler = visible_scaler
        self.full_scaler = full_scaler
        self.target_scale = target_scale

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        start = self.starts[idx]
        end = start + self.horizon
        x_visible = self.visible_scaler.transform(self.pack.x_visible[start:end])
        x_full = self.full_scaler.transform(self.pack.x_full[start:end])
        y = self.pack.y[start:end].astype("float32") / self.target_scale
        status = self.pack.status_idx[start:end].astype("int64")
        wind = self.pack.wind_raw[start:end].astype("float32")
        regime = regime_labels(y)
        return {
            "x_visible": torch.from_numpy(x_visible),
            "x_full": torch.from_numpy(x_full),
            "y": torch.from_numpy(y),
            "status": torch.from_numpy(status),
            "wind": torch.from_numpy(wind),
            "regime": torch.from_numpy(regime),
        }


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


class TeacherGuidedStatusGatedTCN(nn.Module):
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
    ) -> None:
        super().__init__()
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
        attended, _ = self.farm_attention(h_attn, h_attn, h_attn, need_weights=False)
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
            "pred": pred,
            "gate": gate,
            "potential": potential,
            "regime_logits": regime_logits,
        }

def train_teacher_student(
    data: FarmPreparedData,
    starts: list[int],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple["TeacherGuidedStatusGatedTCN", "TeacherGuidedStatusGatedTCN", Standardizer]:
    if not starts:
        raise RuntimeError("No complete training windows are available.")

    full_scaler = fit_scaler(data.train_pack.x_full, starts, args.horizon)
    visible_scaler = fit_scaler(data.train_pack.x_visible, starts, args.horizon)

    teacher_ds = WindowDataset(
        data.train_pack,
        "full",
        starts,
        args.horizon,
        full_scaler,
        data.target_scale,
    )
    student_ds = DistillWindowDataset(
        data.train_pack,
        starts,
        args.horizon,
        visible_scaler,
        full_scaler,
        data.target_scale,
    )
    teacher_loader = DataLoader(
        teacher_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(args.random_state + 1001),
    )
    student_loader = DataLoader(
        student_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(args.random_state + 2001),
    )

    turbine_ids = torch.arange(len(data.turbines), device=device, dtype=torch.long)
    teacher = TeacherGuidedStatusGatedTCN(
        num_features=len(data.full_cols),
        num_turbines=len(data.turbines),
        hidden_size=args.hidden_size,
        turbine_emb_dim=args.turbine_emb_dim,
        status_emb_dim=args.status_emb_dim,
        num_regimes=args.num_regimes,
        gate_floor=args.gate_floor,
        calib_scale_range=args.calib_scale_range,
        calib_bias_range=args.calib_bias_range,
        residual_range=args.residual_range,
        use_bias_head=args.bias_head,
    ).to(device)
    student = TeacherGuidedStatusGatedTCN(
        num_features=len(data.visible_cols),
        num_turbines=len(data.turbines),
        hidden_size=args.hidden_size,
        turbine_emb_dim=args.turbine_emb_dim,
        status_emb_dim=args.status_emb_dim,
        num_regimes=args.num_regimes,
        gate_floor=args.gate_floor,
        calib_scale_range=args.calib_scale_range,
        calib_bias_range=args.calib_bias_range,
        residual_range=args.residual_range,
        use_bias_head=args.bias_head,
    ).to(device)

    train_teacher(teacher, teacher_loader, turbine_ids, args, device)
    train_student(student, teacher, student_loader, turbine_ids, args, device)
    return teacher, student, visible_scaler


def train_teacher(
    model: "TeacherGuidedStatusGatedTCN",
    loader: DataLoader,
    turbine_ids: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for epoch in range(args.teacher_epochs):
        loss_sum = 0.0
        count = 0
        model.train()
        iterator = progress(
            loader,
            args,
            desc=f"teacher {epoch + 1}/{args.teacher_epochs}",
        )
        for batch in iterator:
            batch = to_device(batch, device)
            out = model(batch["x"], turbine_ids, batch["status"], batch["wind"])
            loss = power_loss(
                out["pred"],
                batch["y"],
                args.smooth_l1_weight,
                args.mse_weight,
            )
            loss = loss + args.regime_weight * F.cross_entropy(
                out["regime_logits"].reshape(-1, out["regime_logits"].shape[-1]),
                batch["regime"].reshape(-1),
            )
            loss = loss + args.smooth_weight * smoothness_loss(out["pred"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * batch["y"].numel()
            count += batch["y"].numel()
            set_progress_postfix(iterator, loss=float(loss.detach().cpu()))
        log(f"  teacher epoch {epoch + 1}/{args.teacher_epochs} loss={loss_sum / count:.6f}")


def train_student(
    student: "TeacherGuidedStatusGatedTCN",
    teacher: "TeacherGuidedStatusGatedTCN",
    loader: DataLoader,
    turbine_ids: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    for epoch in range(args.student_epochs):
        loss_sum = 0.0
        count = 0
        student.train()
        iterator = progress(
            loader,
            args,
            desc=f"student {epoch + 1}/{args.student_epochs}",
        )
        for batch in iterator:
            batch = to_device(batch, device)
            with torch.no_grad():
                teacher_out = teacher(batch["x_full"], turbine_ids, batch["status"], batch["wind"])
            student_out = student(batch["x_visible"], turbine_ids, batch["status"], batch["wind"])

            supervised = power_loss(
                student_out["pred"],
                batch["y"],
                args.smooth_l1_weight,
                args.mse_weight,
            )
            distill = F.smooth_l1_loss(student_out["pred"], teacher_out["pred"])
            regime = F.kl_div(
                F.log_softmax(student_out["regime_logits"], dim=-1),
                F.softmax(teacher_out["regime_logits"], dim=-1),
                reduction="none",
            ).sum(dim=-1).mean()
            loss = supervised + args.distill_weight * distill
            loss = loss + args.regime_weight * regime
            loss = loss + args.smooth_weight * smoothness_loss(student_out["pred"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * batch["y"].numel()
            count += batch["y"].numel()
            set_progress_postfix(iterator, loss=float(loss.detach().cpu()))
        log(f"  student epoch {epoch + 1}/{args.student_epochs} loss={loss_sum / count:.6f}")


def predict_test(
    data: FarmPreparedData,
    model: "TeacherGuidedStatusGatedTCN",
    scaler: Standardizer,
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    if len(data.test_pack.times) != args.horizon:
        log(
            f"Warning: test horizon has {len(data.test_pack.times)} full-farm timestamps, "
            f"expected {args.horizon}."
        )
    return predict_window(
        data.test_pack,
        model,
        "visible",
        scaler,
        0,
        args,
        device,
        data.target_scale,
    )


def predict_window(
    pack: AlignedPack,
    model: "TeacherGuidedStatusGatedTCN",
    feature_kind: str,
    scaler: Standardizer,
    start: int,
    args: argparse.Namespace,
    device: torch.device,
    target_scale: float,
) -> np.ndarray:
    model.eval()
    x_source = pack.x_visible if feature_kind == "visible" else pack.x_full
    end = start + args.horizon
    x = scaler.transform(x_source[start:end])
    status = pack.status_idx[start:end].astype("int64")
    wind = pack.wind_raw[start:end].astype("float32")
    turbine_ids = torch.arange(len(pack.turbines), device=device, dtype=torch.long)
    with torch.no_grad():
        out = model(
            torch.from_numpy(x).unsqueeze(0).to(device),
            turbine_ids,
            torch.from_numpy(status).unsqueeze(0).to(device),
            torch.from_numpy(wind).unsqueeze(0).to(device),
        )
    return out["pred"].squeeze(0).detach().cpu().numpy() * target_scale

def regime_labels(y_scaled: np.ndarray) -> np.ndarray:
    labels = np.zeros_like(y_scaled, dtype="int64")
    labels[(y_scaled > 0.02) & (y_scaled <= 0.25)] = 1
    labels[(y_scaled > 0.25) & (y_scaled <= 0.80)] = 2
    labels[y_scaled > 0.80] = 3
    return labels


def power_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth_l1_weight: float = 1.0,
    mse_weight: float = 0.0,
) -> torch.Tensor:
    loss = pred.new_tensor(0.0)
    if smooth_l1_weight:
        loss = loss + smooth_l1_weight * F.smooth_l1_loss(pred, target)
    if mse_weight:
        loss = loss + mse_weight * F.mse_loss(pred, target)
    return loss


def smoothness_loss(pred: torch.Tensor) -> torch.Tensor:
    if pred.shape[1] < 2:
        return pred.new_tensor(0.0)
    return torch.mean(torch.abs(pred[:, 1:] - pred[:, :-1]))


def to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def wind_bin_ids(wind_raw: torch.Tensor, bins: int) -> torch.Tensor:
    # Challenge wind-speed values are normalized to [0, 1] despite the m/s header.
    if bins == 4:
        edges = torch.tensor([0.20, 0.35, 0.50], device=wind_raw.device)
        return torch.bucketize(wind_raw, edges).long()
    edges = torch.linspace(0.0, 1.0, bins + 1, device=wind_raw.device)[1:-1]
    return torch.bucketize(wind_raw, edges).long()


def gather_turbine_bin_table(table: torch.Tensor, bin_ids: torch.Tensor) -> torch.Tensor:
    # table: [N, B], bin_ids: [batch, horizon, N]
    expanded = table.t().unsqueeze(0).unsqueeze(0)
    expanded = expanded.expand(bin_ids.shape[0], bin_ids.shape[1], -1, -1)
    gather_idx = bin_ids.unsqueeze(2)
    return expanded.gather(2, gather_idx).squeeze(2)


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log_device_info(device: torch.device) -> None:
    log(f"Device selected: {device}")
    log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    log(f"torch.cuda.is_available()={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"torch.cuda.device_count()={torch.cuda.device_count()}")
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            total_gb = props.total_memory / 1024**3
            log(f"  cuda:{idx} {props.name}, memory={total_gb:.1f} GB")
        if device.type == "cuda":
            log(f"Using GPU: cuda:{torch.cuda.current_device()} {torch.cuda.get_device_name(device)}")


def progress(loader: DataLoader, args: argparse.Namespace, desc: str) -> Any:
    if args.no_progress or tqdm is None:
        return loader
    return tqdm(loader, desc=desc, leave=False)


def set_progress_postfix(iterator, **kwargs) -> None:
    if hasattr(iterator, "set_postfix"):
        iterator.set_postfix(**kwargs)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

def log(message: str) -> None:
    print(message, flush=True)
