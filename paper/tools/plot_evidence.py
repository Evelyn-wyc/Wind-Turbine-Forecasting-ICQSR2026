"""Manuscript figures and stratified scores from archived experiment evidence."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from table_format import mean_sd
from figure_language import translate


def save_figure(fig, directory: Path, name: str, title: str) -> None:
    fig.savefig(directory / f"{name}.pdf", metadata={"Title": title})
    fig.savefig(directory / f"{name}.png", dpi=200)
    fig.savefig(directory / f"{name}.svg", metadata={"Title": title})
    plt.close(fig)


def plot_additional_evidence(data: pd.DataFrame, screens: dict, groups: pd.DataFrame,
                             figures: Path, generated: Path, language: str = "en") -> dict:
    """Return verification details for figures and stratified scoring identities."""
    screen_groups = [
        ("visible_only", "Shared only"), ("rotor", "+ Rotor speed"),
        ("generator", "+ Generator speed"), ("rotor+generator", "+ Both speeds"),
        ("pitch", "+ Pitch angle"), ("top3", "+ Both speeds and pitch"),
        ("all_privileged", "+ All exclusive variables"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.6), sharey=True, sharex=True,
                             layout="constrained")
    positions = np.arange(len(screen_groups))[::-1]
    for ax, farm in zip(axes, ("WF1", "WF2")):
        for y, (key, _) in zip(positions, screen_groups):
            value = float(screens[farm].loc[key, "rmse_kw"])
            color = "#005A9C" if key == "top3" else "#414B57"
            ax.hlines(y, 0, value, color="#A8B2BF", lw=1.8, zorder=1)
            ax.scatter(value, y, color=color, marker="D" if key == "top3" else "o",
                       s=46, zorder=3)
            ax.annotate(f"{value:.1f}", (value, y), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=11, color=color)
        ax.set_title(farm, loc="left", fontsize=13)
        ax.set_yticks(positions, [translate(label, language) for _, label in screen_groups])
        ax.tick_params(axis="y", length=0, labelsize=11)
        ax.set_xlim(0, 195)
        ax.set_xticks([0, 50, 100, 150])
        ax.grid(axis="x", color="#D8DDE3", lw=.65)
        ax.set_axisbelow(True)
    fig.supxlabel(translate("Held-out training-window RMSE (kW)", language), fontsize=12)
    save_figure(fig, figures, "feature_screen", translate("Historical measured-variable HGB screen", language))

    strata_names = ["truth_low_0_500", "truth_mid_500_1500", "truth_high_1500_plus"]
    strata = groups[groups.group.isin(strata_names)].copy()
    keys = ["farm", "seed", "case"]
    if strata.duplicated(keys + ["group"]).any():
        raise ValueError("Duplicate power-stratum evidence")
    for key, records in strata.groupby(keys):
        if set(records.group) != set(strata_names):
            raise ValueError(f"Incomplete power strata: {key}")
        np.testing.assert_allclose(records.rmse_kw ** 2 * records.rows, records.sse_kw2,
                                   rtol=1e-11)
        whole = data.set_index(keys).loc[key]
        assert records.rows.sum() == whole.rows
        np.testing.assert_allclose(records.sse_kw2.sum(), whole.rmse_kw ** 2 * whole.rows,
                                   rtol=1e-11)
    expected = set(data[data.farm.isin(["WF1", "WF2"])][keys].itertuples(index=False, name=None))
    if set(strata[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Stratified evidence does not cover the scored farm/seed/case grid")
    assert strata.groupby(["farm", "group"]).rows.nunique().eq(1).all()
    summary = strata.groupby(["farm", "case", "group"]).agg(
        rows=("rows", "first"), rmse_mean_kw=("rmse_kw", "mean"),
        rmse_sd_kw=("rmse_kw", "std"),
        bias_mean_kw=("bias_kw", "mean"), sse_mean_kw2=("sse_kw2", "mean"))
    summary.to_csv(generated / "power_strata.csv")

    # Subtract matched-fit errors before calculating dispersion. Predictions are
    # never averaged into an ensemble, and both farms retain a common axis scale.
    methods = [
        ("soft_core3_attention_off", "Distill", "#005A9C", "s"),
    ]
    paired = strata.pivot(index=["farm", "group", "seed"], columns="case", values="rmse_kw")
    range_gains = []
    for farm in ("WF1", "WF2"):
        for group in strata_names:
            values = paired.loc[(farm, group)]
            if len(values) != 3 or values.index.nunique() != 3:
                raise ValueError("Power-range gains require three matched fits")
            for case, *_ in methods:
                gain = values.direct_attention_off - values[case]
                range_gains.append(dict(farm=farm, group=group, case=case,
                    mean_kw=gain.mean(), sd_kw=gain.std(ddof=1)))
    range_gains = pd.DataFrame(range_gains)
    range_gains.to_csv(generated / "power_range_gains.csv", index=False)
    gain_lookup = range_gains.set_index(["farm", "case", "group"])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1), sharex=True, sharey=True,
                             layout="constrained")
    x = np.arange(3)
    for col, farm in enumerate(("WF1", "WF2")):
        ax = axes[col]
        ax.set_title(farm, loc="left", fontsize=13)
        for case, label, color, marker in methods:
            cells = gain_lookup.loc[[(farm, case, group) for group in strata_names]]
            ax.errorbar(x, cells.mean_kw, yerr=cells.sd_kw, color=color, marker=marker,
                ms=5.5, lw=1.8, capsize=3, capthick=1.4, label=label)
        ax.axhline(0, color="#626B76", lw=1., ls="--", zorder=0)
        ax.set_xticks(x, ["<500", "500–1,500", "≥1,500"])
        ax.tick_params(axis="x", labelsize=10.5, length=0)
        ax.grid(axis="y", color="#D8DDE3", lw=.65)
        ax.set_axisbelow(True)
        ax.set_xlim(-.30, 2.30)
    axes[0].set_ylabel(translate("RMSE reduction (kW)", language))
    fig.supxlabel(translate("Measured power range (kW)", language), fontsize=12)
    save_figure(fig, figures, "power_range_errors", translate("RMSE reductions by measured power range", language))

    stratum_labels = [r"$y<500$", r"$500\leq y<1500$", r"$y\geq1500$"]
    cases = ["direct_attention_off", "soft_core3_attention_off"]
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Farm & Power range (kW) & Records & Direct & Distill \\",
             r"\midrule"]
    for farm in ("WF1", "WF2"):
        if farm == "WF2":
            lines.append(r"\midrule")
        for group, label in zip(strata_names, stratum_labels):
            cells = [summary.loc[(farm, case, group)] for case in cases]
            peers = [row.rmse_mean_kw for row in cells]
            scores = [mean_sd(row.rmse_mean_kw, row.rmse_sd_kw, peers) for row in cells]
            lines.append(f"{farm} & {label} & {int(cells[0].rows):,} & "
                         + " & ".join(scores) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (generated / "power_strata_table.tex").write_text("\n".join(lines), encoding="utf-8")
    return {"added_figures": ["feature_screen", "power_range_errors"],
            "added_tables": ["power_strata_table"],
            "power_stratum_rows_checked": len(strata),
            "power_stratum_checks": ["unique grid", "complete bins", "same bin membership",
                                      "bin SSE equals rows times RMSE squared",
                                      "bin counts and SSE reconcile to primary scores"]}


def plot_teacher_effects(gains: pd.DataFrame, figures: Path, generated: Path,
                         language: str = "en") -> dict:
    """Plot already verified paired differences, retaining negative effects."""
    contrasts = [
        ("(a) Adding exclusive measurements", "soft_exclusive_source_gain"),
        ("(b) Enabling teacher attention", "teacher_attention_gain_soft"),
    ]
    farms = ("WF1", "WF2", "pooled")
    selected = gains.loc[
        gains.contrast.isin([key for _, *keys in contrasts for key in keys])
    ].copy()
    if len(selected) != 6 or selected.duplicated(["farm", "contrast"]).any():
        raise ValueError("Teacher-effect plot requires both contrasts in three populations")
    selected.to_csv(generated / "teacher_effects.csv", index=False)
    lookup = selected.set_index(["farm", "contrast"])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), sharex=True, sharey=True,
                             layout="constrained")
    positions = np.array([2, 1, 0])
    for ax, (title, key) in zip(axes, contrasts):
        panel_title = translate(title, language)
        if language == "en":
            panel_title = panel_title.replace("Adding ", "Adding\n").replace("Enabling ", "Enabling\n")
        ax.set_title(panel_title, loc="left", fontsize=11.5, pad=10)
        cells = lookup.loc[[(farm, key) for farm in farms]]
        ax.errorbar(cells.rmse_mean_kw, positions, xerr=cells.rmse_sd_kw,
                    fmt="s", color="#005A9C", ms=6, lw=1.8, capsize=3, capthick=1.4)
        ax.axvline(0, color="#626B76", lw=1., ls="--", zorder=0)
        ax.set_yticks(positions, ["WF1", "WF2", translate("Pooled", language)])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.grid(axis="x", color="#D8DDE3", lw=.65)
        ax.set_axisbelow(True)
        ax.set_ylim(-.5, 2.5)
    extent_lo = float((selected.rmse_mean_kw - selected.rmse_sd_kw).min())
    extent_hi = float((selected.rmse_mean_kw + selected.rmse_sd_kw).max())
    axes[0].set_xlim(min(-.5, extent_lo) - .35, max(.5, extent_hi) + .35)
    fig.supxlabel(translate("Paired RMSE reduction (kW; positive favors added component)", language),
                  fontsize=11.5)
    save_figure(fig, figures, "teacher_effects", translate("Effects of teacher information and attention", language))
    return {"figure": "teacher_effects", "contrasts": 2, "plotted_cells": 6,
            "error_bars": "sample standard deviation of three paired differences",
            "negative_effects_retained": True}
