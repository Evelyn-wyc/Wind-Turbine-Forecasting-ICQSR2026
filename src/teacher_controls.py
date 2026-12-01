"""Protocol checks for the two predeclared teacher-side follow-ups."""
from pathlib import Path
import json

from .study.runtime import sha256

PROTOCOL = "bounded_source_and_teacher_attention_controls"
# These files determine preprocessing, arithmetic, RNG, fitting and predictions.
# Reusing the original reference requires them to be unchanged.
MATCHED_SOURCES = (
    "scripts/ablation_worker.py",
    "scripts/run_masked_adaptation.py",
    "scripts/transfer_mechanism_worker.py",
    "scripts/score_ablation_test.py",
    "src/transfer_mechanisms.py",
    "src/masked_transfer.py",
    "src/study/model.py",
    "src/study/config.py",
    "src/study/runtime.py",
    "src/competition_original/config.py",
    "src/competition_original/data.py",
    "src/competition_original/features.py",
    "src/competition_original/model.py",
    "src/competition_original/validation.py",
)


def make_plan(reference, design, *, farms=None, seeds=None, device=None, smoke=False):
    if reference.get("protocol") != "controlled_teacher_sources_and_transfer_losses":
        raise ValueError("Reference must be the completed transfer_mechanisms run")
    if reference.get("smoke"):
        raise ValueError("Reference must be a formal run, not a smoke test")
    if reference.get("teacher_attention") is not True:
        raise ValueError("Reference teachers must have attention enabled")
    if reference.get("prediction_stages") != ["average", "adapted"]:
        raise ValueError("Reference requires average and adapted predictions")
    if reference.get("primary_stage") != "adapted":
        raise ValueError("Reference primary stage must be adapted")
    if design.get("protocol") != PROTOCOL:
        raise ValueError("Wrong teacher-control design")
    plan = dict(reference)
    plan.update(design)
    # Teacher source/attention now vary by case, not by the old global fields.
    plan.pop("teacher_attention", None)
    plan.pop("teacher_sources", None)
    plan.update(farms=design["farms"] if farms is None else farms,
                seeds=design["seeds"] if seeds is None else seeds,
                device=device or reference["device"], smoke=smoke)
    for key in ("farms", "seeds"):
        if not plan[key] or len(set(plan[key])) != len(plan[key]):
            raise ValueError(f"Empty or duplicate {key}")
        if not set(plan[key]).issubset(reference[key]):
            raise ValueError(f"Reference does not contain requested {key}")
    old = {case["name"]: case for case in reference["cases"]}
    expected = {
        "direct_attention_off": (None, "direct"),
        "soft_shared_attention_off": ("shared", "soft"),
        "soft_core3_attention_off": ("core3", "soft"),
        "bounded_core3_attention_off": ("core3", "bounded"),
    }
    if set(plan["reference_cases"]) != set(expected):
        raise ValueError("Reference case list differs from the predeclared design")
    for name, (source, loss) in expected.items():
        case = old.get(name, {})
        if case.get("source") != source or case.get("loss") != loss or case.get("attention") is not False:
            raise ValueError(f"Incompatible reference case: {name}")
    requested = [
        ("bounded_shared_attention_off", "shared", True, True, "bounded", False),
        ("soft_core3_teacher_attention_off", "core3", False, False, "soft", False),
        ("bounded_core3_teacher_attention_off", "core3", False, False, "bounded", False),
    ]
    keys = ("name", "source", "teacher_attention", "reuse_teacher", "loss", "attention")
    if [tuple(c.get(k) for k in keys) for c in plan["cases"]] != requested:
        raise ValueError("Teacher controls must match the predeclared three cases")
    if smoke:
        # Same architecture and preprocessing as the reference, but tiny fitting budgets.
        plan.update(teacher_epochs=1, student_epochs=2, average_last=2, adaptation_epochs=1)
    return plan


def teacher_key(case):
    return f'{case["source"]}_attention_{"on" if case["teacher_attention"] else "off"}'


def fit_counts(plan):
    cells = len(plan["farms"]) * len(plan["seeds"])
    new = {teacher_key(c) for c in plan["cases"] if not c["reuse_teacher"]}
    reused = {teacher_key(c) for c in plan["cases"] if c["reuse_teacher"]}
    return dict(new_teachers=len(new)*cells, new_deployment_models=len(plan["cases"])*cells,
                reused_teachers=len(reused)*cells,
                reference_deployment_models=len(plan["reference_cases"])*cells)


def check_source_parity(root, reference_manifest):
    for name in MATCHED_SOURCES:
        expected = reference_manifest["source_sha256"].get(name)
        if expected is None or sha256(Path(root)/name) != expected:
            raise ValueError(f"Matched implementation differs from reference: {name}")


def check_environment(current, reference, smoke=False):
    if not smoke and current["critical"] != reference["critical"]:
        differing = [k for k in set(current["critical"]) | set(reference["critical"])
                     if current["critical"].get(k) != reference["critical"].get(k)]
        raise ValueError("Use the original server environment for a matched control; "
                         f"critical fields differ: {differing}")


def verify_hashes(root, entries):
    root = Path(root).resolve()
    for relative, digest in entries.items():
        path = (root/relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Saved artifact missing or changed: {relative}")


def verify_run(run):
    run = Path(run)
    manifest = json.loads((run/"run_manifest.json").read_text())
    if manifest["protocol"] != PROTOCOL:
        raise ValueError("Output directory belongs to another protocol")
    if sha256(run/"resolved_config.json") != manifest["config_sha256"]:
        raise ValueError("Saved configuration changed")
    if sha256(run/"environment.json") != manifest["environment_sha256"]:
        raise ValueError("Saved environment record changed")
    verify_hashes(run/"source", manifest["source_sha256"])
    verify_hashes(run/"reference", manifest["reference"]["files_sha256"])
    return manifest
