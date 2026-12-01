from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config import FARMS, FARM_SEED_OFFSETS, PHASE_SEED_OFFSETS, TARGET_COL, status_to_index
from data import contiguous_segments, maybe_sample_windows, prepare_farm_data, window_starts_from_segments
from model import choose_device, log, log_device_info, predict_test, seed_everything, train_teacher_student
from validation import evaluate_validation_window, flatten_prediction_to_rows, save_validation_diagnostics, select_validation_windows


def main() -> None:
    args = parse_args()
    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    if args.quick:
        args.teacher_epochs = min(args.teacher_epochs, 1)
        args.student_epochs = min(args.student_epochs, 1)
        args.max_windows = args.max_windows or 32
        if args.hidden_size is not None:
            args.hidden_size = min(args.hidden_size, 32)
        args.wf1_hidden_size = min(args.wf1_hidden_size, 32)
        args.wf2_hidden_size = min(args.wf2_hidden_size, 32)
        args.batch_size = min(args.batch_size, 4)

    seed_everything(args.random_state, deterministic=args.deterministic)
    device = choose_device(args.device)
    log_device_info(device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    farm_names = list(FARMS) if args.farm == "all" else [args.farm]
    submission_paths = []
    metric_rows = []
    validation_predictions = []

    for farm in farm_names:
        result = run_farm(farm, FARMS[farm], args, device, output_dir)
        if result.submission_path is not None:
            submission_paths.append(result.submission_path)
        metric_rows.extend(result.metrics)
        validation_predictions.extend(result.validation_predictions)

    if metric_rows:
        pd.DataFrame(metric_rows).to_csv(output_dir / "validation_metrics.csv", index=False)
    if validation_predictions:
        validation_df = pd.concat(validation_predictions, ignore_index=True)
        save_validation_diagnostics(validation_df, output_dir)

    for path in submission_paths:
        log(f"Saved submission file: {path}")
    log(f"Saved deep-model artifacts to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Teacher-guided status-gated farm TCN for turbine-level WPF."
    )
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--team-name",
        default="WT_Challenge",
        help="Team name used in ICQSR2026_<TeamName>_WF*_test.csv outputs.",
    )
    parser.add_argument("--farm", choices=["all", "WF1", "WF2"], default="all")
    parser.add_argument("--horizon", type=int, default=288)
    parser.add_argument("--stride", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=None,
        help=(
            "Shared hidden size for all farms. If omitted, use per-farm defaults: "
            "WF1=64, WF2=64."
        ),
    )
    parser.add_argument("--wf1-hidden-size", type=int, default=64)
    parser.add_argument("--wf2-hidden-size", type=int, default=64)
    parser.add_argument("--turbine-emb-dim", type=int, default=8)
    parser.add_argument("--status-emb-dim", type=int, default=4)
    parser.add_argument("--num-regimes", type=int, default=4)
    parser.add_argument("--teacher-epochs", type=int, default=10)
    parser.add_argument("--student-epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--distill-weight", type=float, default=0.25)
    parser.add_argument(
        "--smooth-l1-weight",
        type=float,
        default=1.0,
        help=(
            "Weight for the supervised SmoothL1 term on scaled power. "
            "Set to 0 with --mse-weight 1.0 to run pure supervised MSE."
        ),
    )
    parser.add_argument(
        "--mse-weight",
        type=float,
        default=1.0,
        help=(
            "Weight for the supervised MSE term on scaled power. "
            "The supervised loss is smooth_l1_weight * SmoothL1 + mse_weight * MSE."
        ),
    )
    parser.add_argument("--regime-weight", type=float, default=0.08)
    parser.add_argument("--smooth-weight", type=float, default=0.01)
    parser.add_argument("--gate-floor", type=float, default=0.0)
    parser.add_argument("--calib-scale-range", type=float, default=0.25)
    parser.add_argument("--calib-bias-range", type=float, default=0.05)
    parser.add_argument("--residual-range", type=float, default=0.10)
    parser.add_argument(
        "--bias-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use trainable global and per-turbine additive bias heads.",
    )
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--reseed-phases",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Optionally reseed each farm/validation/final phase separately. "
            "Disabled by default to keep runs comparable with earlier experiments."
        ),
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic PyTorch settings where available.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--cuda-visible-devices",
        default="",
        help="Optional value for CUDA_VISIBLE_DEVICES, e.g. '0' or '0,1'.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--hard-status-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="At inference, force status != 8 predictions to zero.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Train final models only and skip pseudo-validation.",
    )
    parser.add_argument(
        "--validation-match-stride",
        type=int,
        default=1,
        help=(
            "Candidate stride, in 10-minute full-farm steps, when selecting the "
            "288-step validation window whose status and wind distribution is "
            "closest to the test horizon."
        ),
    )
    return parser.parse_args()


@dataclass
class FarmRunResult:
    submission_path: Path
    metrics: list[dict[str, object]]
    validation_predictions: list[pd.DataFrame]


def run_farm(
    farm: str,
    cfg: dict[str, object],
    args: argparse.Namespace,
    device,
    output_dir: Path,
) -> FarmRunResult:
    args = farm_args(args, farm)
    start_time = time.time()
    data = prepare_farm_data(farm, cfg, args)
    log(f"\n[{farm}] turbines={len(data.turbines)}, target_scale={data.target_scale:.2f}")
    log(
        f"[{farm}] hidden_size={args.hidden_size}, "
        f"bias_head={args.bias_head}, hard_status_gate={args.hard_status_gate}, "
        f"smooth_l1_weight={args.smooth_l1_weight}, mse_weight={args.mse_weight}"
    )
    log(f"[{farm}] visible features={len(data.visible_cols)}, teacher features={len(data.full_cols)}")

    metrics = []
    validation_predictions = []
    validation_windows = []
    if not args.skip_validation:
        validation_windows = select_validation_windows(data, args)
        for window in validation_windows:
            score_text = (
                f", match_score={window.match_score:.6f}"
                if window.match_score is not None
                else ""
            )
            log(
                f"[{farm}] validation window {window.label}: "
                f"{window.start}:{window.end} "
                f"({data.train_pack.times[window.start]} -> "
                f"{data.train_pack.times[window.end - 1]}{score_text})"
            )

    all_starts = window_starts_from_segments(
        contiguous_segments(data.train_pack.times), args.horizon, args.stride
    )
    all_starts = maybe_sample_windows(all_starts, args.max_windows, args.random_state)
    log(f"[{farm}] final train windows={len(all_starts)}")
    if args.reseed_phases:
        reseed_for_phase(args, farm, "final")
    teacher, student, visible_scaler = train_teacher_student(
        data,
        all_starts,
        args,
        device,
    )
    del teacher

    for window in validation_windows:
        val_result = evaluate_validation_window(
            farm,
            data,
            student,
            visible_scaler,
            window,
            args,
            device,
        )
        metrics.append(val_result.metrics)
        validation_predictions.append(val_result.predictions)
        log(
            f"[{farm}] {window.label} MAE={val_result.metrics['mae']:.3f}, "
            f"RMSE={val_result.metrics['rmse']:.3f}, bias={val_result.metrics['bias']:.3f}"
        )

    test_pred = predict_test(data, student, visible_scaler, args, device)
    if args.hard_status_gate:
        test_pred[data.test_pack.status_idx != status_to_index(8)] = 0.0

    filled_test = data.test_template_df.copy()
    filled_test[TARGET_COL] = flatten_prediction_to_rows(
        data.test_pack, test_pred, filled_test
    )
    submission_path = output_dir / f"ICQSR2026_{args.team_name}_{farm}_test.csv"
    filled_test.to_csv(submission_path, index=False)
    log(f"[{farm}] done in {time.time() - start_time:.1f}s")
    return FarmRunResult(
        submission_path=submission_path,
        metrics=metrics,
        validation_predictions=validation_predictions,
    )


def farm_args(args: argparse.Namespace, farm: str) -> argparse.Namespace:
    resolved = copy.copy(args)
    if args.hidden_size is not None:
        resolved.hidden_size = args.hidden_size
    elif farm == "WF1":
        resolved.hidden_size = args.wf1_hidden_size
    elif farm == "WF2":
        resolved.hidden_size = args.wf2_hidden_size
    else:
        raise ValueError(f"Unknown farm: {farm}")
    return resolved


def reseed_for_phase(args: argparse.Namespace, farm: str, phase: str) -> None:
    seed = args.random_state + FARM_SEED_OFFSETS[farm] + PHASE_SEED_OFFSETS[phase]
    seed_everything(seed, deterministic=args.deterministic)
    log(f"[{farm}] {phase} seed={seed}")


if __name__ == "__main__":
    main()
