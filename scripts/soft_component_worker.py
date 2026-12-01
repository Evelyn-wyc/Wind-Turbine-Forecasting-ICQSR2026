"""Reuse one fitted core3 teacher and train the two matched Soft components."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ablation_worker import (prepare_partitions, check_reference_preprocessing,
                             make_model, evaluate, export_model)
from run_masked_adaptation import CompletePanel, Panel
from teacher_control_worker import SmokePanel
from transfer_mechanism_worker import fit_transfer, probe, verified_complete, mark_complete
from src.transfer_mechanisms import TeacherSourcePanel
from src.soft_components import student_config, verify_run
from src.study.runtime import atomic_json, atomic_save, parameter_hash, sha256


def fit_cell(data, metadata, complete, restored, cfg, directory, reference):
    directory, reference = Path(directory), Path(reference)
    todo = [c for c in cfg["cases"] if not verified_complete(directory/c["name"])]
    if not todo:
        print(f"SKIP verified {directory}", flush=True)
        return
    directory.mkdir(parents=True, exist_ok=True)
    atomic_save(directory/"preprocessing.pt", metadata)
    atomic_json(directory/"data_protocol.json", dict(complete=complete.coverage,
        restored=restored.coverage, shared_channels=metadata["visible_cols"],
        full_teacher_channels=metadata["full_cols"], core3=cfg["core3_raw"],
        student_attention=False, teacher_attention=True, reference_preprocessing_verified=True,
        training="supplied train labels only"))
    if cfg["smoke"]:
        complete, restored = SmokePanel(complete), SmokePanel(restored)
    base = TeacherSourcePanel(complete, metadata, "core3", cfg["core3_raw"])
    adaptation = TeacherSourcePanel(restored, metadata, "core3", cfg["core3_raw"])
    teacher = make_model(metadata, cfg, teacher=True, attention=True)
    checkpoint = reference/"teachers/core3/fit/last.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (saved["identity"]["attention"] is not True
            or saved["identity"]["coverage"]["teacher_source"] != "core3"):
        raise ValueError("Expected the saved core3 attention-on teacher")
    teacher.load_state_dict(saved["model"])
    teacher.eval().requires_grad_(False)
    atomic_json(directory/"reused_teacher.json", dict(checkpoint="teachers/core3/fit/last.pt",
        checkpoint_sha256=sha256(checkpoint), parameter_sha256=parameter_hash(teacher)))
    print(f"REUSE core3 teacher {directory}", flush=True)
    reference_identity = json.loads((reference/"soft_core3_attention_off/base/identity.json").read_text())
    for case in todo:
        options = student_config(cfg, case)
        location = directory/case["name"]
        student = make_model(metadata, options, attention=False)
        if parameter_hash(student) != reference_identity["initial_sha256"]:
            raise ValueError("Student initialization differs from full Soft")
        if parameter_hash(teacher) != reference_identity["teacher_sha256"]:
            raise ValueError("Teacher parameters differ from full Soft")
        print(f'RUN {directory} {case["name"]}: power={options["distill_weight"]} '
              f'interval_KL={options["regime_weight"]}', flush=True)
        student, average, _ = fit_transfer(student, base, options, location/"base",
            options["student_epochs"], options["lr"], teacher, "soft",
            average_last=options["average_last"])
        student.load_state_dict(average)
        for stage in options["prediction_stages"]:
            if stage == "adapted":
                student, _, _ = fit_transfer(student, adaptation, options, location/"adaptation",
                    options["adaptation_epochs"], options["adaptation_lr"], teacher, "soft")
            evaluate(data, metadata, None, student, options, location, stage)
            atomic_json(location/f"{stage}_train_probes.json", probe(student, teacher, adaptation,
                dict(options, target_scale=metadata["target_scale"]), "soft"))
        export_model(student, metadata, options, location/"model.pt", False)
        atomic_json(location/"case.json", case)
        mark_complete(location)
        print(f'PREDICTED {case["name"]}; test labels not read', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--farm", choices=["WF1", "WF2"], required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    verify_run(args.run_dir)
    cfg = dict(json.loads((args.run_dir/"resolved_config.json").read_text()), seed=args.seed)
    if args.farm not in cfg["farms"] or args.seed not in cfg["seeds"]:
        raise ValueError("Cell not in saved plan")
    directory = args.run_dir/"results"/args.farm/f"seed_{args.seed}"
    if all(verified_complete(directory/c["name"]) for c in cfg["cases"]):
        print(f"SKIP verified {directory}", flush=True)
        return
    reference = args.run_dir/"reference/results"/args.farm/f"seed_{args.seed}"
    original = json.loads((args.run_dir/"reference/resolved_config.json").read_text())
    data, metadata = prepare_partitions(pd.read_csv(args.data_dir/f"{args.farm}_train.csv"),
        pd.read_csv(args.data_dir/f"{args.farm}_test.csv"), dict(original, seed=args.seed))
    check_reference_preprocessing(metadata,
        torch.load(reference/"preprocessing.pt", map_location="cpu", weights_only=False))
    metadata["config"] = cfg
    metadata["raw_public_features"] = [c for c in data.test_df if c not in
        {"Time", "Wind Turbine Name", "Active Power (kW)"}]
    complete, restored = CompletePanel(data, metadata), Panel(data, metadata)
    if restored.coverage["used_rows"] != len(data.train_df):
        raise ValueError("Continuation must cover all supplied train rows")
    fit_cell(data, metadata, complete, restored, cfg, directory, reference)


if __name__ == "__main__":
    main()
