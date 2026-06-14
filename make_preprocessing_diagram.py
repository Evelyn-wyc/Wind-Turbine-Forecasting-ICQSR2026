from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def draw_box(ax, x: float, y: float, w: float, h: float, title: str, detail: str) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.025,rounding_size=0.03",
        linewidth=1.2,
        edgecolor="#2F3A4A",
        facecolor="#F5F7FA",
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.62,
        title,
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#17202A",
    )
    ax.text(
        x + w / 2,
        y + h * 0.32,
        detail,
        ha="center",
        va="center",
        fontsize=8.2,
        color="#34495E",
    )


def draw_arrow(ax, x0: float, y0: float, x1: float, y1: float) -> None:
    arrow = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.2,
        color="#566573",
    )
    ax.add_patch(arrow)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the preprocessing pipeline figure used in the report."
    )
    parser.add_argument(
        "--output-dir",
        default="report/fig",
        help="Directory where preprocessing_pipeline.png is written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "preprocessing_pipeline.png"

    fig, ax = plt.subplots(figsize=(11.2, 3.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    steps = [
        ("Load", "WF train/test\nSCADA tables"),
        ("Split Features", "teacher: full train\nstudent: test-visible"),
        ("Engineer", "time, wind,\ndirection, farm context"),
        ("Align", "complete farm snapshots\nT x N x C tensors"),
        ("Window", "288-step windows\n10-min contiguous segments"),
        ("Scale", "feature standardization\nfarm target scale"),
    ]

    x0, y, w, h, gap = 0.035, 0.34, 0.135, 0.34, 0.028
    for idx, (title, detail) in enumerate(steps):
        x = x0 + idx * (w + gap)
        draw_box(ax, x, y, w, h, title, detail)
        if idx < len(steps) - 1:
            draw_arrow(ax, x + w + 0.004, y + h / 2, x + w + gap - 0.004, y + h / 2)

    ax.text(
        0.5,
        0.16,
        "The same aligned and scaled student feature space is used for validation and test inference.",
        ha="center",
        va="center",
        fontsize=9,
        color="#2C3E50",
    )

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
