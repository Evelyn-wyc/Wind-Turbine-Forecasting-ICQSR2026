"""Matched decomposition of the recorded Soft student's two guidance terms."""
import json
from pathlib import Path

from .study.runtime import sha256
from .teacher_controls import verify_hashes

PROTOCOL = "soft_power_and_interval_components"


def make_plan(reference, design, *, farms=None, seeds=None, device=None, smoke=False):
    if (reference.get("protocol") != "controlled_teacher_sources_and_transfer_losses"
            or reference.get("smoke") or reference.get("teacher_attention") is not True
            or reference.get("primary_stage") != "adapted"
            or reference.get("prediction_stages") != ["average", "adapted"]):
        raise ValueError("Use the complete formal transfer_mechanisms reference")
    if design.get("protocol") != PROTOCOL:
        raise ValueError("Wrong Soft-component design")
    allowed = {"protocol", "farms", "seeds", "reference_cases", "cases", "contrasts"}
    if set(design) != allowed:
        raise ValueError("Component design must inherit all training settings")
    if design["reference_cases"] != ["direct_attention_off", "soft_core3_attention_off"]:
        raise ValueError("Both matched Direct and full Soft references are required")
    old = {c["name"]: c for c in reference["cases"]}
    for name, source, loss in [("direct_attention_off", None, "direct"),
                                ("soft_core3_attention_off", "core3", "soft")]:
        case = old.get(name, {})
        if (case.get("source") != source or case.get("loss") != loss
                or case.get("attention") is not False):
            raise ValueError(f"Incompatible reference: {name}")
    expected = [("soft_power_only_core3_attention_off", reference["distill_weight"], 0.),
                ("soft_interval_only_core3_attention_off", 0., reference["regime_weight"])]
    if reference["distill_weight"] != .25 or reference["regime_weight"] != .08:
        raise ValueError("Reference must use the paper's 0.25/0.08 guidance weights")
    if len(design["cases"]) != 2:
        raise ValueError("Exactly two component conditions are required")
    for case, (name, power, interval) in zip(design["cases"], expected):
        if case != dict(name=name, source="core3", loss="soft", attention=False,
                        distill_weight=power, regime_weight=interval):
            raise ValueError("Only the student's two guidance weights may change")
    plan = dict(reference, **design)
    plan.update(farms=design["farms"] if farms is None else farms,
                seeds=design["seeds"] if seeds is None else seeds,
                device=device or reference["device"], smoke=smoke)
    for key in ("farms", "seeds"):
        if (not plan[key] or len(set(plan[key])) != len(plan[key])
                or not set(plan[key]).issubset(reference[key])):
            raise ValueError(f"Reference must contain distinct requested {key}")
    if smoke:
        plan.update(student_epochs=2, average_last=2, adaptation_epochs=1)
    return plan


def student_config(plan, case):
    return dict(plan, distill_weight=case["distill_weight"], regime_weight=case["regime_weight"])


def fit_counts(plan):
    cells = len(plan["farms"])*len(plan["seeds"])
    return dict(new_teachers=0, reused_teachers=cells, new_deployment_models=2*cells,
                reference_deployment_models=2*cells)


def verify_run(run):
    run = Path(run)
    manifest = json.loads((run/"run_manifest.json").read_text())
    if manifest["protocol"] != PROTOCOL:
        raise ValueError("Output directory belongs to another protocol")
    for name, key in [("resolved_config.json", "config_sha256"),
                      ("environment.json", "environment_sha256")]:
        if sha256(run/name) != manifest[key]:
            raise ValueError(f"Saved {name} changed")
    verify_hashes(run/"source", manifest["source_sha256"])
    verify_hashes(run/"reference", manifest["reference"]["files_sha256"])
    return manifest
