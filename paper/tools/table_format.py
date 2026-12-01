"""Consistent LaTeX formatting for comparisons of recorded experiment means."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def ranked_number(value: float, peers: Iterable[float] = (), *,
                  higher_better: bool = False, digits: int = 2) -> str:
    """Format a math-mode number; rank unrounded means, not dispersions.

    Exact ties receive the same dense rank. Callers define a comparison group;
    unrelated contrasts, counts, and descriptive quantities should have no peers.
    """
    if not np.isfinite(value):
        raise ValueError("A table value must be finite")
    ordered = sorted(set(float(v) for v in peers), reverse=higher_better)
    if not all(np.isfinite(ordered)):
        raise ValueError("Comparison values must be finite")
    text = f"{value:.{digits}f}"
    if ordered:
        if value not in ordered:
            raise ValueError("The formatted value must belong to its comparison group")
        rank = ordered.index(value)
        if rank == 0:
            return r"\mathbf{" + text + "}"
        if rank == 1:
            return r"\underline{" + text + "}"
    return text


def mean_sd(mean: float, sd: float, peers: Iterable[float] = (), *,
            higher_better: bool = False) -> str:
    """Mean ± sample standard deviation; unavailable SD is marked explicitly."""
    number = ranked_number(mean, peers, higher_better=higher_better)
    if np.isnan(sd):
        return "$" + number + r"$ (---)"
    if not np.isfinite(sd) or sd < 0:
        raise ValueError("Standard deviation must be nonnegative or unavailable")
    return "$" + number + r"\pm" + f"{sd:.2f}" + "$"
