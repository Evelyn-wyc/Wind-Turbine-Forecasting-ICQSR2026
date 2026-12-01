"""Run/resume matched power-only and interval-only Soft student controls."""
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
from run_teacher_controls import check_output_location, score as score_controls
from src.teacher_controls import check_source_parity, check_environment
from src.soft_components import make_plan, fit_counts, verify_run
from src.study.runtime import atomic_json, sha256


def validate_reference(reference, plan):
    from transfer_mechanism_worker import verified_complete
    manifest = verify_snapshot(reference)
    if manifest["status"] != "complete":
        raise ValueError("Reference training must be complete")
    original = json.loads((reference/"resolved_config.json").read_text())
    for farm in plan["farms"]:
        for seed in plan["seeds"]:
            cell = reference/"results"/farm/f"seed_{seed}"
            for name in [*plan["reference_cases"], "teachers/core3"]:
                if not verified_complete(cell/name):
                    raise ValueError(f"Missing reference artifacts: {cell/name}")
            identity = json.loads((cell/"teachers/core3/fit/identity.json").read_text())
            if (identity["attention"] is not True or identity["is_teacher"] is not True
                    or identity["coverage"]["teacher_source"] != "core3"
                    or identity["cfg"] != dict(original, seed=seed)
                    or identity["epochs"] != original["teacher_epochs"]):
                raise ValueError(f"Incompatible core3 teacher: {cell}")
            direct, soft = [json.loads((cell/name/"base/identity.json").read_text())
                            for name in plan["reference_cases"]]
            if direct["initial_sha256"] != soft["initial_sha256"]:
                raise ValueError("Reference Direct and Soft initializations differ")
            for name in ("preprocessing.pt", "data_protocol.json"):
                if not (cell/name).is_file():
                    raise FileNotFoundError(cell/name)
    return manifest


def copy_reference(reference, destination, plan):
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("run_manifest.json", "resolved_config.json", "environment.json"):
        shutil.copy2(reference/name, destination/name)
    for farm in plan["farms"]:
        for seed in plan["seeds"]:
            relative = Path("results")/farm/f"seed_{seed}"
            old, new = reference/relative, destination/relative
            new.mkdir(parents=True)
            for name in ("preprocessing.pt", "data_protocol.json"):
                shutil.copy2(old/name, new/name)
            shutil.copytree(old/"teachers/core3", new/"teachers/core3")
            for case in plan["reference_cases"]:
                (new/case).mkdir()
                for name in ("case.json", "complete.json", "average_predictions.csv",
                             "adapted_predictions.csv"):
                    shutil.copy2(old/case/name, new/case/name)
                for stage in ("base", "adaptation"):
                    (new/case/stage).mkdir()
                    for name in ("identity.json", "history.csv"):
                        shutil.copy2(old/case/stage/name, new/case/stage/name)
    return {str(p.relative_to(destination)): sha256(p)
            for p in sorted(destination.rglob("*")) if p.is_file()}


def verify_results(run, plan):
    from transfer_mechanism_worker import verified_complete
    missing = []
    for farm in plan["farms"]:
        for seed in plan["seeds"]:
            for case in plan["cases"]:
                path = run/"results"/farm/f"seed_{seed}"/case["name"]
                if not verified_complete(path):
                    missing.append(str(path.relative_to(run)))
    return missing


def score(run, data, truth_dir, plan, export=None):
    return score_controls(run, data, truth_dir, plan, export,
        verify_saved=verify_run, verify_complete=verify_results, count_fits=fit_counts,
        scorer_source="scripts/run_soft_components.py")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["check", "train", "score"], default="train")
    p.add_argument("--reference-run", type=Path, default=ROOT/"outputs/transfer_mechanisms_gpu")
    p.add_argument("--output-dir", type=Path, default=ROOT/"outputs/soft_components_gpu")
    p.add_argument("--data-dir", type=Path, default=ROOT/"data/raw/competition")
    p.add_argument("--truth-dir", type=Path)
    p.add_argument("--export-dir", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--farms", choices=["WF1", "WF2"], nargs="+")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.export_dir and args.stage != "score":
        p.error("--export-dir belongs to scoring")
    run, reference, data = [v.resolve() for v in (args.output_dir, args.reference_run, args.data_dir)]
    check_output_location(run, reference, data)
    saved = (run/"run_manifest.json").exists()
    if saved:
        manifest = verify_run(run)
        plan = json.loads((run/"resolved_config.json").read_text())
        for key in ("farms", "seeds", "device"):
            value = getattr(args, key)
            if value is not None and value != plan[key]:
                raise ValueError(f"Resume cannot change {key}")
        if args.smoke and not plan["smoke"]:
            raise ValueError("Cannot resume a formal run as smoke")
    else:
        if args.stage == "score":
            raise FileNotFoundError("Train these controls before scoring")
        original = json.loads((reference/"resolved_config.json").read_text())
        design = json.loads((ROOT/"configs/soft_components.json").read_text())
        plan = make_plan(original, design, farms=args.farms, seeds=args.seeds,
                         device=args.device, smoke=args.smoke)
        old_manifest = validate_reference(reference, plan)
        check_source_parity(ROOT, old_manifest)
    records = verify_inputs(data, plan["farms"])
    expected = manifest["data"] if saved else {name: old_manifest["data"][name] for name in records}
    if records != expected:
        raise ValueError("Input CSVs differ from the matched reference")
    counts = fit_counts(plan)
    print(f"PLAN {counts}; primary stage={plan['primary_stage']}; smoke={plan['smoke']}", flush=True)
    if args.stage == "score":
        score(run, data, (args.truth_dir or data).resolve(), plan,
              args.export_dir.resolve() if args.export_dir else None)
        return
    import torch
    if plan["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate the server icqsr environment")
    worker_env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS=str(plan["threads"]), MKL_NUM_THREADS=str(plan["threads"]))
    current = environment(plan)
    current["worker_environment"] = {k: worker_env[k] for k in
        ("CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    previous = json.loads(((run if saved else reference)/"environment.json").read_text())
    check_environment(current, previous, smoke=plan["smoke"] and not saved)
    if args.stage == "check":
        print("PREFLIGHT PASSED. No files or models created.", flush=True)
        return
    if not saved:
        status = capture(["git", "status", "--porcelain"])
        code_status = capture(["git", "status", "--porcelain", "--",
                               "src", "scripts", "configs", "data/manifest.json"])
        revision = capture(["git", "rev-parse", "HEAD"])
        if not plan["smoke"] and (code_status.get("returncode") != 0
                or code_status["stdout"].strip() or revision.get("returncode") != 0):
            raise RuntimeError("Commit/pull training source and configuration before a formal run")
        if run.exists() and any(run.iterdir()):
            raise ValueError("Use a new/empty output or resume its existing manifest")
        run.mkdir(parents=True, exist_ok=True)
        for folder in ("src", "scripts", "configs"):
            shutil.copytree(ROOT/folder, run/"source"/folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (run/"source/data").mkdir()
        shutil.copy2(ROOT/"data/manifest.json", run/"source/data/manifest.json")
        hashes = copy_reference(reference, run/"reference", plan)
        atomic_json(run/"resolved_config.json", plan)
        atomic_json(run/"environment.json", current)
        manifest = dict(protocol=plan["protocol"], status="running", data=records,
            git=revision, git_status=status, smoke=plan["smoke"], fit_counts=counts,
            created_utc=datetime.now(timezone.utc).isoformat(),
            config_sha256=sha256(run/"resolved_config.json"),
            environment_sha256=sha256(run/"environment.json"),
            source_sha256={str(v.relative_to(run/"source")): sha256(v)
                           for v in sorted((run/"source").rglob("*")) if v.is_file()},
            reference=dict(original_path=str(reference), git=old_manifest["git"], files_sha256=hashes))
        atomic_json(run/"run_manifest.json", manifest)
    for farm in plan["farms"]:
        for seed in plan["seeds"]:
            worker_env["PYTHONHASHSEED"] = str(seed)
            stream([sys.executable, str(run/"source/scripts/soft_component_worker.py"),
                "--run-dir", str(run), "--data-dir", str(data), "--farm", farm,
                "--seed", str(seed)], run, worker_env)
    missing = verify_results(run, plan)
    manifest.update(status="complete" if not missing else "partial", incomplete_cases=missing)
    atomic_json(run/"run_manifest.json", manifest)
    print(f"TRAINING {manifest['status']}: {run}. Score in a separate step.", flush=True)


if __name__ == "__main__":
    main()
