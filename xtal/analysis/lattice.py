"""Time-average statistics that respect autocorrelation. Naive sigma/sqrt(N)
lies about MD data; block averaging is the honest estimator."""
from __future__ import annotations
import numpy as np

_NAMES = ("a", "b", "c", "alpha", "beta", "gamma")


def block_average(x: np.ndarray) -> tuple[float, float]:
    """Blocking with max error over levels retaining >= 32 blocks (dof >= 31),
    excluding noise-dominated regimes with fewer degrees of freedom. Falls back
    to the first level if the input is too short to ever reach 32 blocks."""
    x = np.asarray(x, dtype=float)
    mean = float(x.mean())
    errors_with_nblocks = []
    data = x.copy()
    while len(data) >= 8:
        err = data.std(ddof=1) / np.sqrt(len(data))
        errors_with_nblocks.append((len(data), err))
        n = len(data) // 2
        data = 0.5 * (data[: 2 * n : 2] + data[1: 2 * n : 2])

    if not errors_with_nblocks:
        return mean, float("nan")

    # Only consider levels with >= 32 blocks (dof >= 31) to exclude noise tail
    eligible = [err for nblocks, err in errors_with_nblocks if nblocks >= 32]
    if eligible:
        return mean, float(max(eligible))
    else:
        # Fallback for short series: use level with most blocks (first level)
        return mean, float(errors_with_nblocks[0][1])


def cellpar_stats(cellpars: np.ndarray) -> dict[str, tuple[float, float]]:
    arr = np.asarray(cellpars, dtype=float)
    return {name: block_average(arr[:, i]) for i, name in enumerate(_NAMES)}
