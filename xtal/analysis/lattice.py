"""Time-average statistics that respect autocorrelation. Naive sigma/sqrt(N)
lies about MD data; block averaging is the honest estimator."""
from __future__ import annotations
import numpy as np

_NAMES = ("a", "b", "c", "alpha", "beta", "gamma")


def block_average(x: np.ndarray) -> tuple[float, float]:
    """Flyvbjerg-Petersen blocking: halve resolution until the error estimate
    plateaus; report the maximum (conservative)."""
    x = np.asarray(x, dtype=float)
    mean = float(x.mean())
    errors = []
    data = x.copy()
    while len(data) >= 8:
        errors.append(data.std(ddof=1) / np.sqrt(len(data)))
        n = len(data) // 2
        data = 0.5 * (data[: 2 * n : 2] + data[1: 2 * n : 2])
    return mean, float(max(errors)) if errors else float("nan")


def cellpar_stats(cellpars: np.ndarray) -> dict[str, tuple[float, float]]:
    arr = np.asarray(cellpars, dtype=float)
    return {name: block_average(arr[:, i]) for i, name in enumerate(_NAMES)}
