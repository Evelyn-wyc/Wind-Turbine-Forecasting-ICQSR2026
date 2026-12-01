"""Archive and plot selected full-horizon official-test deployment forecasts.

Run ``python paper/tools/forecast_examples.py --import-evidence`` to reconstruct this
versioned evidence from completed prediction exports. The normal paper build
reads the archived numerical files and does not load raw data or model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from table_format import mean_sd

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidence/forecast_examples_20261115"
FILES = ("turbine_metrics.csv", "turbine_paired_gains.csv", "turbine_summary.csv",
         "farm_metrics.csv", "selected_predictions.csv", "selected_summary.csv",
         "selection.json", "provenance.json")
FARMS = ("WF1", "WF2")
SEEDS = (17, 29, 42)
CASES = {"direct": "direct_attention_off", "soft": "soft_core3_attention_off"}
METRICS = ("rmse_kw", "mae_kw", "bias_kw")
SELECTION_RULE = ("Within each farm, retain turbines with positive paired RMSE reduction "
                  "in all three fits, then select the largest mean paired reduction; "
                  "break exact ties by ascending turbine identifier. Score all 288 official-test "
                  "records per turbine, without selecting a time subwindow.")
DETAIL_POINTS = 36
DETAIL_RULE = ("Within each selected turbine, examine all windows of 36 consecutive "
               "observations. Among windows with a positive paired RMSE reduction in "
               "every fit, select the largest mean paired reduction; break exact ties "
               "by earliest start. Full-horizon scores retain all 288 observations.")


def _scores(error: np.ndarray) -> dict:
    return dict(rows=len(error), rmse_kw=float(np.sqrt(np.mean(error ** 2))),
                mae_kw=float(np.mean(np.abs(error))), bias_kw=float(np.mean(error)))


def _summaries(metrics: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    scores = metrics.groupby(["farm", "turbine", "model"]).agg(
        rows=("rows", "first"), rmse_mean_kw=("rmse_kw", "mean"),
        rmse_sd_kw=("rmse_kw", "std"), mae_mean_kw=("mae_kw", "mean"),
        mae_sd_kw=("mae_kw", "std"), bias_mean_kw=("bias_kw", "mean"))
    summary = pairs.groupby(["farm", "turbine"]).agg(
        rows=("rows", "first"), rmse_gain_mean_kw=("rmse_gain_kw", "mean"),
        rmse_gain_sd_kw=("rmse_gain_kw", "std"),
        rmse_improved_fits=("rmse_gain_kw", lambda x: int((x > 0).sum())),
        mae_gain_mean_kw=("mae_gain_kw", "mean"), mae_gain_sd_kw=("mae_gain_kw", "std"))
    for model in CASES:
        values = scores.xs(model, level="model").drop(columns="rows")
        summary = summary.join(values.add_prefix(model + "_"))
    return summary.reset_index()


def _select(summary: pd.DataFrame) -> dict[str, int]:
    selected = {}
    for farm in FARMS:
        eligible = summary[summary.farm.eq(farm) & summary.rmse_improved_fits.eq(len(SEEDS))]
        if eligible.empty:
            raise ValueError(f"No turbine improves in all three fits: {farm}")
        winner = eligible.sort_values(["rmse_gain_mean_kw", "turbine"],
                                      ascending=[False, True]).iloc[0]
        selected[farm] = int(winner.turbine)
    return selected


def _select_detail_window(frame: pd.DataFrame) -> dict:
    """Choose a six-hour illustration from paired errors, retaining every fit."""
    ordered = [frame[frame.seed.eq(seed)].sort_values("time") for seed in SEEDS]
    times = pd.DatetimeIndex(ordered[0].time)
    for fit in ordered:
        if len(fit) != 288 or not np.array_equal(fit.time, times):
            raise ValueError("Detail selection requires aligned complete-horizon forecasts")
    errors = {}
    for model in CASES:
        values = np.stack([fit[model + "_kw"].to_numpy() - fit.truth_kw.to_numpy()
                           for fit in ordered])
        windows = np.lib.stride_tricks.sliding_window_view(values, DETAIL_POINTS, axis=1)
        errors[model] = np.sqrt(np.mean(windows ** 2, axis=-1))
    gains = errors["direct"] - errors["soft"]
    eligible = np.flatnonzero((gains > 0).all(axis=0))
    if not len(eligible):
        raise ValueError("No six-hour interval improves RMSE in every fit")
    best = int(eligible[np.argmax(gains[:, eligible].mean(axis=0))])
    return dict(start_time=str(times[best]), end_time=str(times[best + DETAIL_POINTS - 1]),
                records=DETAIL_POINTS,
                direct_rmse_mean_kw=float(errors["direct"][:, best].mean()),
                direct_rmse_sd_kw=float(errors["direct"][:, best].std(ddof=1)),
                distill_rmse_mean_kw=float(errors["soft"][:, best].mean()),
                distill_rmse_sd_kw=float(errors["soft"][:, best].std(ddof=1)),
                rmse_gain_mean_kw=float(gains[:, best].mean()),
                rmse_gain_sd_kw=float(gains[:, best].std(ddof=1)),
                improved_fits=int((gains[:, best] > 0).sum()))


def import_evidence() -> None:
    """Verify all twelve exact prediction exports and archive the selection audit."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.competition_data import read_and_verify_test_truth

    source = ROOT / "outputs/transfer_mechanisms_gpu"
    hashes = {}

    def record(path: Path) -> Path:
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def read_json(path: Path) -> dict:
        return json.loads(record(path).read_text())

    plan = read_json(source / "resolved_config.json")
    manifest = read_json(source / "run_manifest.json")
    data_manifest = read_json(ROOT / "data/manifest.json")["files"]
    if (manifest["status"] != "complete" or plan["smoke"]
            or tuple(plan["farms"]) != FARMS or tuple(plan["seeds"]) != SEEDS
            or plan["primary_stage"] != "adapted"):
        raise ValueError("The examples require the complete primary three-fit experiment")
    archived = pd.read_csv(record(ROOT / "evidence/transfer_mechanisms_20260916/metrics.csv"))
    archived = archived[archived.farm.isin(FARMS) & archived.stage.eq("adapted")
                        & archived.case.isin(CASES.values())].copy()
    archive_keys = ["farm", "seed", "case"]
    if len(archived) != 12 or archived.duplicated(archive_keys).any():
        raise ValueError("Incomplete archived farm-level primary scores")
    archived = archived.set_index(archive_keys)
    turbine_scores, farm_scores, source_predictions = [], [], {}
    for farm in FARMS:
        test_path = record(ROOT / f"data/raw/competition/{farm}_test.csv")
        truth_path = record(ROOT / f"data/raw/competition/ICQSR2026_{farm}_test.xlsx")
        for path in (test_path, truth_path):
            if hashes[str(path.relative_to(ROOT))] != data_manifest[path.name]["sha256"]:
                raise ValueError(f"Competition data hash differs from its manifest: {path}")
        if hashes[str(test_path.relative_to(ROOT))] != manifest["data"][test_path.name]["sha256"]:
            raise ValueError("Released test data differs from the completed experiment")
        test = pd.read_csv(test_path, parse_dates=["Time"])
        truth = read_and_verify_test_truth(truth_path, test).astype(float)
        turbine_ids = sorted(pd.to_numeric(test.iloc[:, 0], errors="raise").astype(int).unique())
        if len(turbine_ids) != {"WF1": 22, "WF2": 19}[farm]:
            raise ValueError(f"Unexpected official-test turbine population: {farm}")
        times = pd.DatetimeIndex(sorted(test.Time.unique()))
        if len(times) != 288 or not (np.diff(times.to_numpy(dtype="datetime64[ns]"))
                                    == np.timedelta64(10, "m")).all():
            raise ValueError("Official test must retain the complete 288-point horizon")
        predictions = {}
        for model, case in CASES.items():
            for seed in SEEDS:
                path = record(source / f"results/{farm}/seed_{seed}/{case}/adapted_predictions.csv")
                frame = pd.read_csv(path, parse_dates=["Time"])
                if list(frame.columns) != list(test.columns) or len(frame) != len(test):
                    raise ValueError(f"Prediction schema or row count differs: {path}")
                for column in test.columns[:-1]:
                    if column == "Time":
                        if not np.array_equal(frame[column], test[column]):
                            raise ValueError(f"Prediction time order differs: {path}")
                    else:
                        np.testing.assert_allclose(frame[column].to_numpy(float),
                            test[column].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)
                prediction = frame["Active Power (kW)"].to_numpy(float)
                if not np.isfinite(prediction).all():
                    raise ValueError(f"Nonfinite predictions: {path}")
                predictions[model, seed] = prediction
                score = _scores(prediction - truth)
                reference = archived.loc[(farm, seed, case)]
                if score["rows"] != int(reference.rows):
                    raise ValueError("Recomputed farm-level row count differs")
                np.testing.assert_allclose([score[m] for m in METRICS],
                                           reference[list(METRICS)].to_numpy(float),
                                           atol=1e-9, rtol=0)
                farm_scores.append(dict(farm=farm, seed=seed, model=model, case=case,
                                        stage="adapted", **score))
                for turbine in turbine_ids:
                    mask = test.iloc[:, 0].eq(turbine).to_numpy()
                    if mask.sum() != 288 or not np.array_equal(test.loc[mask, "Time"], times):
                        raise ValueError("A turbine has incomplete or reordered test timestamps")
                    turbine_scores.append(dict(farm=farm, turbine=int(turbine), seed=seed,
                        model=model, case=case, **_scores(prediction[mask] - truth[mask])))
        source_predictions[farm] = (test, truth, predictions)

    metrics = pd.DataFrame(turbine_scores)
    pair_keys = ["farm", "turbine", "seed", "rows"]
    direct = metrics[metrics.model.eq("direct")].set_index(pair_keys)
    soft = metrics[metrics.model.eq("soft")].set_index(pair_keys)
    pairs = direct[list(METRICS)].subtract(soft[list(METRICS)]).rename(
        columns={"rmse_kw": "rmse_gain_kw", "mae_kw": "mae_gain_kw", "bias_kw": "bias_gain_kw"}
    ).reset_index()
    summary = _summaries(metrics, pairs)
    selected = _select(summary)
    summary["selected"] = [selected[f] == t for f, t in zip(summary.farm, summary.turbine)]
    selected_metrics = metrics[[selected[f] == t for f, t in zip(metrics.farm, metrics.turbine)]]
    selected_summary = selected_metrics.groupby(["farm", "turbine", "model"]).agg(
        rows=("rows", "first"), rmse_mean_kw=("rmse_kw", "mean"),
        rmse_sd_kw=("rmse_kw", "std"), mae_mean_kw=("mae_kw", "mean"),
        mae_sd_kw=("mae_kw", "std"), bias_mean_kw=("bias_kw", "mean")).reset_index()
    traces, populations = [], []
    for farm, turbine in selected.items():
        test, truth, predictions = source_predictions[farm]
        mask = test.iloc[:, 0].eq(turbine).to_numpy()
        for seed in SEEDS:
            traces.append(pd.DataFrame(dict(farm=farm, turbine=turbine, seed=seed,
                time=test.loc[mask, "Time"].to_numpy(), truth_kw=truth[mask],
                direct_kw=predictions["direct", seed][mask], soft_kw=predictions["soft", seed][mask])))
        group = summary[summary.farm.eq(farm)]
        populations.append(dict(farm=farm, turbines=len(group),
            improved_mean_rmse=int((group.rmse_gain_mean_kw > 0).sum()),
            improved_all_three_fits=int(group.rmse_improved_fits.eq(3).sum()),
            tied_mean_rmse=int(group.rmse_gain_mean_kw.eq(0).sum()),
            median_gain_kw=float(group.rmse_gain_mean_kw.median()),
            median_positive_gain_kw=float(group.loc[group.rmse_gain_mean_kw > 0,
                                                     "rmse_gain_mean_kw"].median()),
            minimum_gain_kw=float(group.rmse_gain_mean_kw.min()),
            maximum_gain_kw=float(group.rmse_gain_mean_kw.max()),
            selected_turbine=turbine,
            first_time=str(test.loc[mask, "Time"].min()),
            last_time=str(test.loc[mask, "Time"].max())))
    tables = {"turbine_metrics.csv": metrics, "turbine_paired_gains.csv": pairs,
              "turbine_summary.csv": summary, "farm_metrics.csv": pd.DataFrame(farm_scores),
              "selected_predictions.csv": pd.concat(traces, ignore_index=True),
              "selected_summary.csv": selected_summary}
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    for filename, frame in tables.items():
        frame.to_csv(EVIDENCE / filename, index=False)
    selection = dict(rule=SELECTION_RULE, selected=selected, populations=populations,
                     retrospective=True, scored_points_per_turbine=288,
                     fit_seeds=list(SEEDS), gain_definition="Direct RMSE minus Distill RMSE, within fit")
    (EVIDENCE / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    record(Path(__file__).resolve())
    evidence_hashes = {filename: hashlib.sha256((EVIDENCE / filename).read_bytes()).hexdigest()
                       for filename in FILES if filename != "provenance.json"}
    provenance = dict(source_sha256=hashes, evidence_sha256=evidence_hashes,
        evaluation="Official test, previously inspected; exploratory retrospective illustration",
        cases=CASES, stage="adapted", seeds=list(SEEDS), prediction_exports_verified=12,
        farm_metric_cells_verified=12, turbine_metric_cells=len(metrics),
        paired_turbine_cells=len(pairs), selected_prediction_rows=sum(len(t) for t in traces),
        truth_verification="Official workbook inputs and row order agree with released test",
        selection_rule=SELECTION_RULE,
        plotted_predictions="Arithmetic mean across three fits for visualization",
        plotted_errors="Mean prediction minus observed power at each timestamp",
        score_aggregation="Score each fit separately, then report mean and sample SD (ddof=1)",
        uncertainty="Dispersion across these three fitted seeds; not a population confidence interval")
    (EVIDENCE / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def build_forecast_examples(evidence: Path, generated: Path, figures: Path, table,
                            language: str = "en") -> dict:
    """Render paired language versions and retain the full turbine selection audit."""
    from plot_evidence import save_figure
    from figure_language import translate
    if language not in ("en", "zh"):
        raise ValueError("Forecast examples support en and zh")
    provenance = json.loads((evidence / "provenance.json").read_text())
    for filename, expected_hash in provenance["evidence_sha256"].items():
        if hashlib.sha256((evidence / filename).read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Forecast evidence content differs from the source audit: {filename}")
    selection = json.loads((evidence / "selection.json").read_text())
    metrics = pd.read_csv(evidence / "turbine_metrics.csv")
    pairs = pd.read_csv(evidence / "turbine_paired_gains.csv")
    recorded = pd.read_csv(evidence / "turbine_summary.csv")
    traces = pd.read_csv(evidence / "selected_predictions.csv", parse_dates=["time"])
    selected_scores = pd.read_csv(evidence / "selected_summary.csv")
    keys = ["farm", "turbine", "seed", "model"]
    expected = {(f, t, s, m) for f in FARMS for t in range(1, {"WF1": 22, "WF2": 19}[f] + 1)
                for s in SEEDS for m in CASES}
    if metrics.duplicated(keys).any() or set(metrics[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete 41-turbine, three-fit audit")
    if not metrics.rows.eq(288).all() or not np.isfinite(metrics[list(METRICS)]).all().all():
        raise ValueError("Invalid turbine-level scoring evidence")
    pair_keys = ["farm", "turbine", "seed"]
    if pairs.duplicated(pair_keys).any() or len(pairs) != 123:
        raise ValueError("Incomplete paired turbine gains")
    for model in CASES:
        values = metrics[metrics.model.eq(model)].set_index(pair_keys)
        if model == "direct":
            recomputed_pairs = values[list(METRICS)]
        else:
            recomputed_pairs = recomputed_pairs.subtract(values[list(METRICS)])
    for metric, gain in (("rmse_kw", "rmse_gain_kw"), ("mae_kw", "mae_gain_kw")):
        np.testing.assert_allclose(recomputed_pairs[metric].sort_index(),
            pairs.set_index(pair_keys)[gain].sort_index(), rtol=0, atol=1e-10)
    summary = _summaries(metrics, pairs)
    if _select(summary) != selection["selected"]:
        raise ValueError("Recorded illustrated turbines differ from the stated selection rule")
    check_columns = [c for c in summary.columns if c not in ("farm", "turbine")]
    np.testing.assert_allclose(summary.set_index(["farm", "turbine"])[check_columns].sort_index(),
        recorded.set_index(["farm", "turbine"])[check_columns].sort_index(), atol=1e-10, rtol=0)
    selected = selection["selected"]
    all_scores = metrics.set_index(keys)
    plotted, details = {}, {}
    for farm, turbine in selected.items():
        frame = traces[traces.farm.eq(farm)].copy()
        if (len(frame) != 864 or not frame.turbine.eq(turbine).all()
                or frame.duplicated(["seed", "time"]).any() or set(frame.seed) != set(SEEDS)):
            raise ValueError("Selected trajectory grid is incomplete")
        for seed, fit in frame.groupby("seed"):
            fit = fit.sort_values("time")
            if len(fit) != 288 or not fit.time.diff().dropna().eq(pd.Timedelta(minutes=10)).all():
                raise ValueError("Selected forecasts must retain all 288 consecutive timestamps")
            for model in CASES:
                score = _scores(fit[model + "_kw"].to_numpy() - fit.truth_kw.to_numpy())
                archived_score = all_scores.loc[(farm, turbine, seed, model)]
                np.testing.assert_allclose([score[m] for m in METRICS],
                                           archived_score[list(METRICS)].to_numpy(float),
                                           rtol=0, atol=1e-9)
        if not frame.groupby("time").truth_kw.nunique().eq(1).all():
            raise ValueError("Observed power differs across fitted-seed traces")
        plotted[farm] = frame.groupby("time")[["truth_kw", "direct_kw", "soft_kw"]].mean().reset_index()
        details[farm] = _select_detail_window(frame)
    recomputed_selected = metrics[[selected[f] == t for f, t in zip(metrics.farm, metrics.turbine)]]
    recomputed_selected = recomputed_selected.groupby(["farm", "turbine", "model"]).agg(
        rows=("rows", "first"), rmse_mean_kw=("rmse_kw", "mean"), rmse_sd_kw=("rmse_kw", "std"),
        mae_mean_kw=("mae_kw", "mean"), mae_sd_kw=("mae_kw", "std"), bias_mean_kw=("bias_kw", "mean"))
    np.testing.assert_allclose(recomputed_selected.sort_index(),
        selected_scores.set_index(["farm", "turbine", "model"]).sort_index(), rtol=0, atol=1e-10)
    generated.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    selected_scores.to_csv(generated / "forecast_examples_summary.csv", index=False)
    detail_scores = pd.DataFrame([dict(farm=farm, turbine=selected[farm], **details[farm])
                                 for farm in FARMS])
    detail_scores.to_csv(generated / "forecast_detail_windows.csv", index=False)
    recorded.to_csv(generated / "forecast_all_turbines.csv", index=False)
    pairs.to_csv(generated / "forecast_all_turbine_paired_gains.csv", index=False)
    selected_lookup = selected_scores.set_index(["farm", "turbine", "model"])
    gain_lookup = summary.set_index(["farm", "turbine"])
    rows = []
    for farm, turbine in selected.items():
        direct = selected_lookup.loc[(farm, turbine, "direct")]
        soft = selected_lookup.loc[(farm, turbine, "soft")]
        gain = gain_lookup.loc[(farm, turbine)]
        rows.append(" & ".join([farm, str(turbine),
            mean_sd(direct.rmse_mean_kw, direct.rmse_sd_kw, [direct.rmse_mean_kw, soft.rmse_mean_kw]),
            mean_sd(soft.rmse_mean_kw, soft.rmse_sd_kw, [direct.rmse_mean_kw, soft.rmse_mean_kw]),
            mean_sd(gain.rmse_gain_mean_kw, gain.rmse_gain_sd_kw),
            mean_sd(direct.mae_mean_kw, direct.mae_sd_kw, [direct.mae_mean_kw, soft.mae_mean_kw]),
            mean_sd(soft.mae_mean_kw, soft.mae_sd_kw, [direct.mae_mean_kw, soft.mae_mean_kw])]))
    table("forecast_examples_table.tex", "@{}llrrrrr@{}",
        "Farm & Turbine & Direct RMSE & Distill RMSE & Paired reduction & Direct MAE & Distill MAE", rows)
    rows = []
    for row in summary.sort_values(["farm", "turbine"]).itertuples():
        marker = r"$^{\ast}$" if selected[row.farm] == row.turbine else ""
        rows.append(" & ".join([row.farm, str(row.turbine) + marker,
            mean_sd(row.direct_rmse_mean_kw, row.direct_rmse_sd_kw,
                    [row.direct_rmse_mean_kw, row.soft_rmse_mean_kw]),
            mean_sd(row.soft_rmse_mean_kw, row.soft_rmse_sd_kw,
                    [row.direct_rmse_mean_kw, row.soft_rmse_mean_kw]),
            mean_sd(row.rmse_gain_mean_kw, row.rmse_gain_sd_kw),
            f"{row.rmse_improved_fits}/3"]))
    table("forecast_all_turbines_table.tex", "@{}llrrrr@{}",
        "Farm & Turbine & Direct RMSE & Distill RMSE & Paired reduction & Improved fits", rows)

    text = {key: translate(value, language) for key, value in {
        "observed": "Observed", "power": "Power (kW)", "error": "Prediction error (kW)",
        "time": "Official-test time", "turbine": "turbine",
        "title": "Full-horizon forecasts and six-hour error details",
    }.items()}
    date_format = "%d %b\n%H:%M" if language == "en" else "%m-%d\n%H:%M"
    colors = {"truth": "#171717", "direct": "#C62828", "soft": "#005A9C"}
    detail_frames = {}
    for farm, frame in plotted.items():
        detail = details[farm]
        detail_frames[farm] = frame[frame.time.between(pd.Timestamp(detail["start_time"]),
                                                       pd.Timestamp(detail["end_time"]))]
    detail_errors = np.concatenate([
        (frame[["direct_kw", "soft_kw"]].to_numpy() - frame.truth_kw.to_numpy()[:, None]).ravel()
        for frame in detail_frames.values()])
    low, high = min(0., detail_errors.min()), max(0., detail_errors.max())
    padding = .08 * (high - low)
    error_limits = (float(np.floor((low - padding) / 50) * 50),
                    float(np.ceil((high + padding) / 50) * 50))
    with plt.rc_context({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), sharey="row",
                                 gridspec_kw={"height_ratios": [1.7, 1.1]}, layout="constrained")
        for col, farm in enumerate(FARMS):
            turbine, frame = selected[farm], plotted[farm]
            detail, zoom = details[farm], detail_frames[farm]
            top, bottom = axes[0, col], axes[1, col]
            top.set_title(f"({'ab'[col]}) {farm}-{text['turbine']}{turbine}",
                          loc="left", fontsize=12.5, pad=9)
            bottom.set_title(f"({'cd'[col]}) {farm}-{text['turbine']}{turbine}",
                             loc="left", fontsize=12.5, pad=9)
            top.axvspan(pd.Timestamp(detail["start_time"]), pd.Timestamp(detail["end_time"]),
                        color="#CBD4DE", alpha=.55, zorder=0)
            top.plot(frame.time, frame.truth_kw, color=colors["truth"], lw=.8,
                     marker=".", markersize=2.3, markevery=(6, 12),
                     label=text["observed"], zorder=2)
            for model, line, label in (("direct", "-", "Direct"),
                                       ("soft", (0, (4, 2.5)), "Distill")):
                marker = "o" if model == "soft" else None
                width = .9 if model == "soft" else 1.
                zorder = 4 if model == "soft" else 3
                top.plot(frame.time, frame[model + "_kw"], color=colors[model],
                         lw=width, ls=line, marker=marker, markersize=2.8, markevery=12,
                         markerfacecolor="none", markeredgewidth=.85,
                         label=label, zorder=zorder)
                bottom.plot(zoom.time, zoom[model + "_kw"] - zoom.truth_kw,
                            color=colors[model], lw=width, ls=line, marker=marker,
                            markersize=3., markevery=3, markerfacecolor="none",
                            markeredgewidth=.85, label=label, zorder=zorder)
            top.set_ylim(0, 2300)
            bottom.set_ylim(*error_limits)
            bottom.axhline(0, color="#414B57", lw=1., ls=":", zorder=1)
            for ax in (top, bottom):
                ax.set_xlabel(text["time"])
                ax.grid(axis="y", color="#D8DDE3", lw=.65)
                ax.xaxis.set_major_formatter(mdates.DateFormatter(date_format))
                ax.tick_params(labelsize=10.5)
            top.set_xlim(frame.time.min(), frame.time.max())
            top.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
            bottom.set_xlim(zoom.time.min(), zoom.time.max())
            bottom.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        axes[0, 0].set_ylabel(text["power"])
        axes[1, 0].set_ylabel(text["error"])
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center",
                   ncol=3, frameon=False, fontsize=12, handlelength=3.4)
        save_figure(fig, figures, "forecast_examples", text["title"])
    result = dict(evaluation=provenance["evaluation"], selected_turbines=selected,
        selection_rule=selection["rule"], full_horizon_points_per_turbine=288,
        prediction_exports_verified=12, archived_farm_metric_cells_verified=12,
        turbine_metric_cells_verified=len(metrics), paired_turbine_cells_verified=len(pairs),
        selected_trace_rows_verified=len(traces),
        plotted_predictions="Mean across three fits for visualization only",
        score_aggregation=provenance["score_aggregation"], populations=selection["populations"],
        detail_selection_rule=DETAIL_RULE,
        detail_windows=detail_scores.to_dict(orient="records"),
        detail_error_limits_kw=list(error_limits),
        curve_colors=colors,
        upper_panels="All 288 official-test records, with the six-hour detail interval shaded",
        lower_panels="Mean prediction minus observed power within the shaded interval")
    (generated / "forecast_examples_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-evidence", action="store_true", required=True)
    parser.parse_args()
    import_evidence()
