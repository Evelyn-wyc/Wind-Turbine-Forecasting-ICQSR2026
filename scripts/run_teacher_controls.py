"""Matched teacher-side controls; train without test labels, score separately."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_ablation import verify_inputs
from run_reference import capture
from run_study import environment
from run_transfer_mechanisms import stream, verify_snapshot
from src.study.runtime import atomic_json, sha256
from src.teacher_controls import (make_plan, teacher_key, fit_counts, check_source_parity,
                                  check_environment, verify_run)


def validate_reference(reference, plan):
    """Validate original artifacts before reusing any teacher or prediction."""
    from transfer_mechanism_worker import verified_complete
    manifest = verify_snapshot(reference)
    if manifest["status"] != "complete":
        raise ValueError("The reference run must be complete")
    original = json.loads((reference/"resolved_config.json").read_text())
    for farm in plan["farms"]:
        for seed in plan["seeds"]:
            cell = reference/"results"/farm/f"seed_{seed}"
            for relative in [*plan["reference_cases"], "teachers/shared"]:
                if not verified_complete(cell/relative):
                    raise ValueError(f"Missing reference artifacts: {cell/relative}")
            identity = json.loads((cell/"teachers/shared/fit/identity.json").read_text())
            if (identity["attention"] is not True or identity["is_teacher"] is not True
                    or identity["coverage"]["teacher_source"] != "shared"
                    or identity["cfg"] != dict(original, seed=seed)
                    or identity["epochs"] != original["teacher_epochs"]):
                raise ValueError(f"Incompatible shared Teacher: {cell}")
            for name in ["preprocessing.pt", "data_protocol.json"]:
                if not (cell/name).is_file():
                    raise FileNotFoundError(cell/name)
            if not verified_complete(cell/"teachers/core3"):
                raise ValueError(f"Missing reference core3 Teacher: {cell}")
    return manifest


def copy_reference(reference, destination, plan):
    """Keep only needed reference artifacts, portable across server/local paths."""
    destination.mkdir(parents=True, exist_ok=False)
    for name in ["run_manifest.json", "resolved_config.json", "environment.json"]:
        shutil.copy2(reference/name, destination/name)
    for farm in plan["farms"]:
        for seed in plan["seeds"]:
            relative = Path("results")/farm/f"seed_{seed}"
            old, new = reference/relative, destination/relative
            new.mkdir(parents=True)
            for name in ["preprocessing.pt", "data_protocol.json"]:
                shutil.copy2(old/name, new/name)
            shutil.copytree(old/"teachers/shared", new/"teachers/shared")
            shutil.copy2(old/"teachers/core3/fit/identity.json",
                         new/"teacher_attention_on_core3_identity.json")
            for case in plan["reference_cases"]:
                (new/case).mkdir()
                # The original complete.json is retained as provenance. Its full
                # checkpoint set stays in the original run; this bundle has its own hashes.
                for name in ["case.json", "complete.json", "average_predictions.csv",
                             "adapted_predictions.csv"]:
                    shutil.copy2(old/case/name, new/case/name)
                (new/case/"base").mkdir()
                shutil.copy2(old/case/"base/identity.json", new/case/"base/identity.json")
    return {str(p.relative_to(destination)): sha256(p)
            for p in sorted(destination.rglob("*")) if p.is_file()}


def verify_results(run, plan):
    from transfer_mechanism_worker import verified_complete
    missing = []
    for farm in plan["farms"]:
        for seed in plan["seeds"]:
            cell = run/"results"/farm/f"seed_{seed}"
            names = [c["name"] for c in plan["cases"]]
            names += [f"teachers/{key}" for key in sorted(
                {teacher_key(c) for c in plan["cases"] if not c["reuse_teacher"]})]
            for name in names:
                if not verified_complete(cell/name):
                    missing.append(str((cell/name).relative_to(run)))
    return missing


def score(run, data, truth_dir, plan, export=None, *, verify_saved=None,
          verify_complete=None, count_fits=None, scorer_source=None):
    """Post-training only: join predictions by turbine/time and score all seeds."""
    if plan["smoke"]:
        raise ValueError("Smoke runs are pipeline checks, not reportable comparisons")
    if export and export.exists():
        raise FileExistsError(f"Use a new export directory: {export}")
    (verify_saved or verify_run)(run)
    missing = (verify_complete or verify_results)(run, plan)
    if missing:
        raise ValueError(f"Finish training before scoring: {missing}")
    import numpy as np
    import pandas as pd
    from src.competition_data import read_and_verify_test_truth
    from src.transfer_mechanisms import summarize_metrics
    from score_ablation_test import checked_predictions
    expected = json.loads((run/"source/data/manifest.json").read_text())["files"]
    rows, provenance = [], {}
    sources = {name: run/"reference/results" for name in plan["reference_cases"]}
    sources.update({c["name"]: run/"results" for c in plan["cases"]})
    for farm in plan["farms"]:
        test = pd.read_csv(data/f"{farm}_test.csv", parse_dates=["Time"])
        truth_path = truth_dir/f"ICQSR2026_{farm}_test.xlsx"
        if sha256(truth_path) != expected[truth_path.name]["sha256"]:
            raise ValueError(f"Truth workbook hash differs: {truth_path}")
        truth = read_and_verify_test_truth(truth_path, test).astype(float)
        provenance[truth_path.name] = sha256(truth_path)
        for seed in plan["seeds"]:
            for case, root in sources.items():
                for stage in plan["prediction_stages"]:
                    path = root/farm/f"seed_{seed}"/case/f"{stage}_predictions.csv"
                    error = checked_predictions(path, test)-truth
                    rows.append(dict(farm=farm, seed=seed, case=case, stage=stage,
                        rows=len(error), rmse_kw=float(np.sqrt(np.mean(error**2))),
                        mae_kw=float(abs(error).mean()), bias_kw=float(error.mean())))
                    provenance[str(path.relative_to(run))] = sha256(path)
    frame, pairs = summarize_metrics(pd.DataFrame(rows), plan)
    output = run/"aggregated"
    output.mkdir(exist_ok=True)
    frame.to_csv(output/"metrics.csv", index=False)
    pairs.to_csv(output/"paired_gains.csv", index=False)
    frame[frame.stage == plan["primary_stage"]].groupby(["farm", "case"]).agg(
        seeds=("seed", "nunique"), rmse_mean_kw=("rmse_kw", "mean"),
        rmse_sd_kw=("rmse_kw", "std"), mae_mean_kw=("mae_kw", "mean"),
        mae_sd_kw=("mae_kw", "std")).to_csv(output/"summary.csv")
    pairs[pairs.stage == plan["primary_stage"]].groupby(["farm", "contrast"]).agg(
        seeds=("seed", "nunique"), rmse_gain_mean_kw=("rmse_gain_kw", "mean"),
        rmse_gain_sd_kw=("rmse_gain_kw", "std"),
        improved_seeds=("rmse_gain_kw", lambda v: int((v > 0).sum())),
        mae_gain_mean_kw=("mae_gain_kw", "mean"),
        mae_gain_sd_kw=("mae_gain_kw", "std")).to_csv(output/"contrast_summary.csv")
    atomic_json(output/"coverage.json", dict(complete=True, smoke=False,
        farms=plan["farms"], seeds=plan["seeds"], cases=list(sources),
        primary_stage=plan["primary_stage"], fit_counts=(count_fits or fit_counts)(plan),
        gain_sign="reference error minus candidate error; see resolved_config contrasts",
        evaluation="Previously inspected official test; follow-up comparison",
        source_sha256=provenance, run_manifest_sha256=sha256(run/"run_manifest.json")))
    atomic_json(output/"scorer.json", dict(
        source_sha256={name: sha256(ROOT/name) for name in sorted({
            scorer_source or "scripts/run_teacher_controls.py", "scripts/run_teacher_controls.py",
            "scripts/score_ablation_test.py", "src/competition_data.py",
            "src/transfer_mechanisms.py"})},
        python=sys.version, numpy=np.__version__, pandas=pd.__version__))
    if export:
        export.mkdir(parents=True, exist_ok=False)
        shutil.copytree(output, export/"aggregated")
        for name in ["run_manifest.json", "resolved_config.json", "environment.json"]:
            shutil.copy2(run/name, export/name)
        print(f"EXPORTED aggregate tables only: {export}", flush=True)
    print(pd.read_csv(output/"summary.csv").to_string(index=False), flush=True)
    print(pd.read_csv(output/"contrast_summary.csv").to_string(index=False), flush=True)
    print(f"SCORED {output}", flush=True)


def check_output_location(run, reference, data):
    for protected in [reference, data, ROOT]:
        if run == protected or protected.is_relative_to(run):
            raise ValueError(f"Output directory would contain protected inputs: {protected}")
    if run.is_relative_to(reference) or run.is_relative_to(data):
        raise ValueError("New output must be outside the reference and data directories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["check", "train", "score"], default="train")
    parser.add_argument("--reference-run", type=Path, default=ROOT/"outputs/transfer_mechanisms_gpu")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/teacher_controls_gpu")
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data/raw/competition")
    parser.add_argument("--truth-dir", type=Path)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--farms", choices=["WF1", "WF2"], nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.export_dir and args.stage != "score":
        parser.error("--export-dir belongs to scoring")
    run, reference, data = (p.resolve() for p in
                           [args.output_dir, args.reference_run, args.data_dir])
    check_output_location(run, reference, data)
    saved = (run/"run_manifest.json").exists()
    if saved:
        manifest = verify_run(run)
        plan = json.loads((run/"resolved_config.json").read_text())
        for key in ["farms", "seeds", "device"]:
            value = getattr(args, key)
            if value is not None and value != plan[key]:
                raise ValueError(f"Resume cannot change {key}")
        if args.smoke and not plan["smoke"]:
            raise ValueError("Cannot resume a formal run as smoke")
    else:
        if args.stage == "score":
            raise FileNotFoundError("Train this experiment before scoring")
        original = json.loads((reference/"resolved_config.json").read_text())
        design = json.loads((ROOT/"configs/teacher_controls.json").read_text())
        plan = make_plan(original, design, farms=args.farms, seeds=args.seeds,
                         device=args.device, smoke=args.smoke)
        old_manifest = validate_reference(reference, plan)
        check_source_parity(ROOT, old_manifest)
    records = verify_inputs(data, plan["farms"])
    expected_data = manifest["data"] if saved else {
        name: old_manifest["data"][name] for name in records}
    if records != expected_data:
        raise ValueError("Training/prediction input CSVs differ from reference")
    counts = fit_counts(plan)
    print(f"PLAN {counts}; primary stage={plan['primary_stage']}; smoke={plan['smoke']}", flush=True)
    if args.stage == "score":
        score(run, data, (args.truth_dir or data).resolve(), plan,
              args.export_dir.resolve() if args.export_dir else None)
        return
    import torch
    if plan["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use the server icqsr environment")
    worker_env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS=str(plan["threads"]), MKL_NUM_THREADS=str(plan["threads"]))
    current = environment(plan)
    current["worker_environment"] = {k: worker_env[k] for k in
        ["CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]}
    previous = json.loads(((run if saved else reference)/"environment.json").read_text())
    check_environment(current, previous, smoke=plan["smoke"] and not saved)
    if args.stage == "check":
        print("PREFLIGHT PASSED. No files or models created.", flush=True)
        return
    if not saved:
        status, revision = capture(["git", "status", "--porcelain"]), capture(["git", "rev-parse", "HEAD"])
        if not plan["smoke"] and (status.get("returncode") != 0
                or status["stdout"].strip() or revision.get("returncode") != 0):
            raise RuntimeError("Commit/pull source before a formal run; working tree must be clean")
        if run.exists() and any(run.iterdir()):
            raise ValueError("Use a new or empty output directory")
        run.mkdir(parents=True, exist_ok=True)
        for directory in ["src", "scripts", "configs"]:
            shutil.copytree(ROOT/directory, run/"source"/directory,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (run/"source/data").mkdir()
        shutil.copy2(ROOT/"data/manifest.json", run/"source/data/manifest.json")
        reference_hashes = copy_reference(reference, run/"reference", plan)
        atomic_json(run/"resolved_config.json", plan)
        atomic_json(run/"environment.json", current)
        manifest = dict(protocol=plan["protocol"], status="running", data=records,
            git=revision, git_status=status, smoke=plan["smoke"],
            created_utc=datetime.now(timezone.utc).isoformat(), fit_counts=counts,
            config_sha256=sha256(run/"resolved_config.json"),
            environment_sha256=sha256(run/"environment.json"),
            source_sha256={str(p.relative_to(run/"source")): sha256(p)
                           for p in sorted((run/"source").rglob("*")) if p.is_file()},
            reference=dict(original_path=str(reference), git=old_manifest["git"],
                files_sha256=reference_hashes))
        atomic_json(run/"run_manifest.json", manifest)
    for farm in plan["farms"]:
        for seed in plan["seeds"]:
            worker_env["PYTHONHASHSEED"] = str(seed)
            stream([sys.executable, str(run/"source/scripts/teacher_control_worker.py"),
                "--run-dir", str(run), "--data-dir", str(data),
                "--farm", farm, "--seed", str(seed)], run, worker_env)
    missing = verify_results(run, plan)
    manifest.update(status="complete" if not missing else "partial", incomplete_cases=missing)
    atomic_json(run/"run_manifest.json", manifest)
    print(f"TRAINING {manifest['status']}: {run}. Score in a separate step.", flush=True)


if __name__ == "__main__":
    main()
