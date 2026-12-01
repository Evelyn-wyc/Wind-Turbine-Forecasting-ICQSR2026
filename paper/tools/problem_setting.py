"""Render the observed wind--power relationships in the challenge training data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_language import translate
from plot_evidence import save_figure


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidence/problem_setting_20261117"
FILES = ("wind_power_density.csv", "wind_power_bins.csv", "input_availability.csv",
         "provenance.json")
FARMS = ("WF1", "WF2")
TURBINE = "Wind Turbine Name"
WIND = "30-Second Average Wind Speed (m/s)"
POWER = "Active Power (kW)"
EXCLUSIVE = {"rotor": "Rotor Speed (rpm)", "generator": "Generator Speed (rpm)",
             "pitch": "Pitch Angle (°)"}
MIN_BIN_RECORDS = 30
SELECTION_RULE = "Use the smallest turbine identifier in each farm; retain all operating states."


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_evidence() -> None:
    """Archive aggregate counts and bin summaries from the authorized training files."""
    manifest = json.loads((ROOT / "data/manifest.json").read_text())["files"]
    samples, availability, sources, metadata = {}, [], {}, {}
    for farm in FARMS:
        train_path = ROOT / f"data/raw/competition/{farm}_train.csv"
        test_path = ROOT / f"data/raw/competition/{farm}_test.csv"
        for path in (train_path, test_path):
            digest = _digest(path)
            if digest != manifest[path.name]["sha256"]:
                raise ValueError(f"Challenge-file hash differs from its manifest: {path}")
            sources[str(path.relative_to(ROOT))] = digest
        train_columns = pd.read_csv(train_path, nrows=0).columns.tolist()
        test_columns = pd.read_csv(test_path, nrows=0).columns.tolist()
        shared = [column for column in train_columns if column in test_columns and column != POWER]
        availability.append(dict(farm=farm, group="shared", training=1, test=1,
                                 source_columns=json.dumps(shared, ensure_ascii=False)))
        for group, column in EXCLUSIVE.items():
            if column not in train_columns or column in test_columns:
                raise ValueError(f"Selected channel no longer has training-only availability: {column}")
            availability.append(dict(farm=farm, group=group, training=1, test=0,
                                     source_columns=json.dumps([column], ensure_ascii=False)))
        frame = pd.read_csv(train_path, usecols=[TURBINE, WIND, POWER])
        ids = pd.to_numeric(frame[TURBINE], errors="raise")
        selected = int(ids.min())
        chosen = frame[ids.eq(selected)].copy()
        wind = pd.to_numeric(chosen[WIND], errors="raise").to_numpy(float)
        power = pd.to_numeric(chosen[POWER], errors="raise").to_numpy(float)
        finite = np.isfinite(wind) & np.isfinite(power)
        if not ((wind[finite] >= 0) & (wind[finite] <= 1)).all():
            raise ValueError("The released wind-speed scale has changed")
        samples[farm] = (wind[finite], power[finite])
        metadata[farm] = dict(turbine=selected, training_rows=len(chosen),
                              plotted_rows=int(finite.sum()), excluded_nonfinite=int((~finite).sum()),
                              wind_min=float(wind[finite].min()), wind_max=float(wind[finite].max()),
                              power_min_kw=float(power[finite].min()),
                              power_max_kw=float(power[finite].max()))

    power_low = min(-50., float(np.floor(min(p.min() for _, p in samples.values()) / 100) * 100))
    power_high = float(np.ceil(max(p.max() for _, p in samples.values()) / 100) * 100)
    wind_edges = np.linspace(0., 1., 121)
    power_edges = np.linspace(power_low, power_high, 121)
    trend_edges = np.linspace(0., 1., 41)
    densities, bins = [], []
    for farm, (wind, power) in samples.items():
        turbine = metadata[farm]["turbine"]
        histogram, _, _ = np.histogram2d(wind, power, bins=[wind_edges, power_edges])
        assert int(histogram.sum()) == len(wind)
        xbin, ybin = np.nonzero(histogram)
        densities.append(pd.DataFrame(dict(farm=farm, turbine=turbine, wind_bin=xbin,
            power_bin=ybin, records=histogram[xbin, ybin].astype(int))))
        groups = np.minimum(np.searchsorted(trend_edges, wind, side="right") - 1, 39)
        for index in range(40):
            values = power[groups == index]
            bins.append(dict(farm=farm, turbine=turbine, wind_bin=index,
                wind_left=float(trend_edges[index]), wind_right=float(trend_edges[index + 1]),
                wind_midpoint=float((trend_edges[index] + trend_edges[index + 1]) / 2),
                records=len(values),
                mean_power_kw=float(values.mean()) if len(values) else np.nan,
                median_power_kw=float(np.median(values)) if len(values) else np.nan))
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    pd.concat(densities, ignore_index=True).to_csv(EVIDENCE / FILES[0], index=False)
    pd.DataFrame(bins).to_csv(EVIDENCE / FILES[1], index=False)
    pd.DataFrame(availability).to_csv(EVIDENCE / FILES[2], index=False)
    provenance = dict(source_sha256=sources, selection_rule=SELECTION_RULE,
        wind_field=WIND, power_field=POWER,
        wind_scale="Released normalized values; no inverse physical-unit conversion supplied",
        observations="Training observations only; all operating states retained",
        wind_edges=wind_edges.tolist(), power_edges=power_edges.tolist(),
        trend_bin_width=.025, minimum_trend_bin_records=MIN_BIN_RECORDS,
        target_excluded_from_inputs=POWER, samples=metadata,
        evidence_sha256={name: _digest(EVIDENCE / name) for name in FILES[:-1]})
    (EVIDENCE / FILES[-1]).write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")


def build_problem_setting(evidence: Path, generated: Path, figures: Path,
                          language: str = "en") -> dict:
    """Plot the same audited aggregate training observations in both languages."""
    provenance = json.loads((evidence / "provenance.json").read_text())
    for name, digest in provenance["evidence_sha256"].items():
        if _digest(evidence / name) != digest:
            raise ValueError(f"Problem-setting evidence differs from its audit: {name}")
    density = pd.read_csv(evidence / FILES[0])
    bins = pd.read_csv(evidence / FILES[1])
    wind_edges = np.asarray(provenance["wind_edges"])
    power_edges = np.asarray(provenance["power_edges"])
    for farm in FARMS:
        expected_rows = provenance["samples"][farm]["plotted_rows"]
        if density[density.farm.eq(farm)].records.sum() != expected_rows:
            raise ValueError("Density plot loses training observations")
        if bins[bins.farm.eq(farm)].records.sum() != expected_rows:
            raise ValueError("Wind bins lose training observations")
    generated.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for name, frame in (("density", density), ("bins", bins)):
        frame.to_csv(generated / f"problem_setting_{name}.csv", index=False)

    cmap = mcolors.LinearSegmentedColormap.from_list("wind_power_density", ["#A1ABB5", "#273747"])
    norm = mcolors.LogNorm(vmin=1, vmax=int(density.records.max()))
    with plt.rc_context({"font.size": 12}):
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.15), sharex=True, sharey=True,
                                 layout="constrained")
        for panel, (ax, farm) in enumerate(zip(axes, FARMS)):
            counts = np.zeros((len(wind_edges) - 1, len(power_edges) - 1))
            cells = density[density.farm.eq(farm)]
            counts[cells.wind_bin.to_numpy(int), cells.power_bin.to_numpy(int)] = cells.records
            ax.pcolormesh(wind_edges, power_edges, np.ma.masked_less(counts.T, 1),
                          cmap=cmap, norm=norm, shading="flat", rasterized=True, zorder=1)
            trend = bins[bins.farm.eq(farm)].sort_values("wind_bin")
            median = trend.median_power_kw.where(trend.records.ge(MIN_BIN_RECORDS))
            ax.plot(trend.wind_midpoint, median, color="#005A9C", lw=2.6,
                    label=translate("Binned median", language), zorder=3)
            turbine = provenance["samples"][farm]["turbine"]
            ax.set_title(f"({'ab'[panel]}) {farm}, {translate('turbine', language)} {turbine}",
                         loc="left", fontsize=13, pad=10)
            ax.set_xlim(wind_edges[0], wind_edges[-1])
            ax.set_ylim(power_edges[0], power_edges[-1])
            ax.set_xticks([0., .25, .5, .75, 1.])
            ax.set_yticks([0, 500, 1000, 1500, 2000])
            ax.tick_params(labelsize=10.5)
            ax.grid(axis="y", color="#D1D8DF", lw=.6, zorder=0)
        axes[0].set_ylabel(translate("Active power (kW)", language), fontsize=12)
        axes[0].legend(loc="lower right", bbox_to_anchor=(1., .08), frameon=False,
                       fontsize=11, handlelength=1.8)
        fig.supxlabel(translate("30-second mean wind speed (released scale)", language),
                      fontsize=12, fontweight="semibold")
        save_figure(fig, figures, "problem_setting",
                    translate("Observed wind--power relationships", language))

    result = dict(training_data_only=True, selection_rule=provenance["selection_rule"],
        samples=provenance["samples"], observations_retained=int(density.records.sum()),
        wind_scale=provenance["wind_scale"],
        trend="Observed medians in width-0.025 wind bins with at least 30 observations")
    (generated / "problem_setting_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-evidence", action="store_true", required=True)
    parser.parse_args()
    import_evidence()
