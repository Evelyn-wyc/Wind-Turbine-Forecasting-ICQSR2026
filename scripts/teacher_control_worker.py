"""Train one farm/seed of teacher controls; never read test-label workbooks."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ablation_worker import (prepare_partitions, check_reference_preprocessing,
                             make_model, fit_stage, evaluate, export_model)
from run_masked_adaptation import CompletePanel, Panel
from transfer_mechanism_worker import fit_transfer, probe, verified_complete, mark_complete
from src.transfer_mechanisms import TeacherSourcePanel
from src.teacher_controls import teacher_key, verify_run
from src.study.runtime import atomic_json, atomic_save, parameter_hash, sha256


class SmokePanel(torch.utils.data.Dataset):
    """Two windows for an explicitly non-comparable pipeline check."""
    def __init__(self, panel):
        self.panel = panel
        self.indices = sorted(set([0, len(panel)-1]))
        self.coverage = dict(panel.coverage, smoke_windows=self.indices,
                             smoke_only=True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.panel[self.indices[index]]


def fit_cell(data, metadata, complete, restored, cfg, directory, reference):
    """Same fit functions and reset seeds as the archived experiment."""
    directory, reference = Path(directory), Path(reference)
    todo = [c for c in cfg["cases"] if not verified_complete(directory/c["name"])]
    if not todo:
        print(f'SKIP verified {directory}', flush=True)
        return
    directory.mkdir(parents=True, exist_ok=True)
    atomic_save(directory/"preprocessing.pt", metadata)
    atomic_json(directory/"data_protocol.json", dict(
        complete=complete.coverage, restored=restored.coverage,
        shared_channels=metadata["visible_cols"], full_teacher_channels=metadata["full_cols"],
        core3=cfg["core3_raw"], training="supplied train only; no test labels read",
        student_attention=False, reference_preprocessing_verified=True))
    if cfg["smoke"]:
        complete, restored = SmokePanel(complete), SmokePanel(restored)
    teachers, panels = {}, {}
    for case in todo:
        key = teacher_key(case)
        if key in teachers:
            continue
        base = TeacherSourcePanel(complete, metadata, case["source"], cfg["core3_raw"])
        adaptation = TeacherSourcePanel(restored, metadata, case["source"], cfg["core3_raw"])
        panels[key] = base, adaptation
        teacher = make_model(metadata, cfg, teacher=True, attention=case["teacher_attention"])
        if case["reuse_teacher"]:
            checkpoint = reference/"teachers"/case["source"]/"fit/last.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved["identity"]["attention"] != case["teacher_attention"]:
                raise ValueError("Reused teacher attention differs")
            teacher.load_state_dict(saved["model"])
            atomic_json(directory/f"reused_{key}.json", dict(
                checkpoint=str(checkpoint.relative_to(reference)),
                checkpoint_sha256=sha256(checkpoint), parameter_sha256=parameter_hash(teacher),
                source=case["source"], teacher_attention=case["teacher_attention"]))
            print(f'REUSE teacher {key} {directory}', flush=True)
        else:
            location = directory/"teachers"/key
            original = json.loads((reference/"teacher_attention_on_core3_identity.json").read_text())
            if parameter_hash(teacher) != original["initial_sha256"]:
                raise ValueError("Teacher initial parameters differ from attention-on reference")
            if verified_complete(location):
                saved = torch.load(location/"fit/last.pt", map_location="cpu", weights_only=False)
                teacher.load_state_dict(saved["model"])
            else:
                print(f'TRAIN teacher {key} {directory}', flush=True)
                teacher, _, _ = fit_stage(teacher, base, cfg, location/"fit",
                    cfg["teacher_epochs"], cfg["lr"], is_teacher=True)
                mark_complete(location)
        teachers[key] = teacher.eval().requires_grad_(False)
    for case in todo:
        key = teacher_key(case)
        teacher, (base, adaptation) = teachers[key], panels[key]
        location = directory/case["name"]
        print(f'RUN {directory} {case["name"]} teacher_attention={case["teacher_attention"]} '
              f'student_attention={case["attention"]}', flush=True)
        student = make_model(metadata, cfg, attention=case["attention"])
        original = json.loads((reference/"direct_attention_off/base/identity.json").read_text())
        if parameter_hash(student) != original["initial_sha256"]:
            raise ValueError("Deployment-model initial parameters differ from reference")
        student, averaged, _ = fit_transfer(student, base, cfg, location/"base",
            cfg["student_epochs"], cfg["lr"], teacher, case["loss"],
            average_last=cfg["average_last"])
        student.load_state_dict(averaged)
        for stage in cfg["prediction_stages"]:
            if stage == "adapted":
                student, _, _ = fit_transfer(student, adaptation, cfg, location/"adaptation",
                    cfg["adaptation_epochs"], cfg["adaptation_lr"], teacher, case["loss"])
            evaluate(data, metadata, None, student, cfg, location, stage)
            atomic_json(location/f"{stage}_train_probes.json",
                probe(student, teacher, adaptation, dict(cfg, target_scale=metadata["target_scale"]),
                      case["loss"]))
        export_model(student, metadata, cfg, location/"model.pt", case["attention"])
        atomic_json(location/"case.json", case)
        mark_complete(location)
        print(f'PREDICTED {case["name"]}; test labels not read', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--farm", choices=["WF1", "WF2"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    verify_run(args.run_dir)
    plan = json.loads((args.run_dir/"resolved_config.json").read_text())
    if args.farm not in plan["farms"] or args.seed not in plan["seeds"]:
        raise ValueError("Cell not in the saved plan")
    cfg = dict(plan, seed=args.seed)
    directory = args.run_dir/"results"/args.farm/f"seed_{args.seed}"
    if all(verified_complete(directory/c["name"]) for c in cfg["cases"]):
        print(f"SKIP verified {args.farm} seed={args.seed}", flush=True)
        return
    reference = args.run_dir/"reference/results"/args.farm/f"seed_{args.seed}"
    original = json.loads((args.run_dir/"reference/resolved_config.json").read_text())
    # Even a smoke check uses the reference's full preprocessing, not an eight-window scaler.
    data, metadata = prepare_partitions(
        pd.read_csv(args.data_dir/f"{args.farm}_train.csv"),
        pd.read_csv(args.data_dir/f"{args.farm}_test.csv"), dict(original, seed=args.seed))
    saved = torch.load(reference/"preprocessing.pt", map_location="cpu", weights_only=False)
    check_reference_preprocessing(metadata, saved)
    metadata["config"] = cfg
    metadata["raw_public_features"] = [c for c in data.test_df if c not in
        {"Time", "Wind Turbine Name", "Active Power (kW)"}]
    complete, restored = CompletePanel(data, metadata), Panel(data, metadata)
    if restored.coverage["used_rows"] != len(data.train_df):
        raise ValueError("Continuation does not cover all training rows")
    fit_cell(data, metadata, complete, restored, cfg, directory, reference)


if __name__ == "__main__":
    main()
