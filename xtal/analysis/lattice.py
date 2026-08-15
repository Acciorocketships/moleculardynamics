"""Time-average statistics that respect autocorrelation. Naive sigma/sqrt(N)
lies about MD data; block averaging is the honest estimator."""
from __future__ import annotations
import numpy as np

_NAMES = ("a", "b", "c", "alpha", "beta", "gamma")


def block_average(x: np.ndarray) -> tuple[float, float]:
    """Flyvbjerg-Petersen plateau detection: walk levels from finest to coarsest,
    detecting where errors stabilize within their combined uncertainty. Report the
    error at plateau onset. Keep >= 32 block eligibility floor (no level with
    fewer than 32 blocks is selected or used as comparison partner). If no plateau
    is detected among eligible levels, fall back to max over eligible levels."""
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

    # Filter to eligible levels (>= 32 blocks)
    eligible_indices = [i for i, (nblocks, _) in enumerate(errors_with_nblocks)
                        if nblocks >= 32]
    if not eligible_indices:
        # Fallback: all < 32 blocks, take max over all computed levels
        return mean, float(max([err for _, err in errors_with_nblocks]))

    # Detect plateau using Flyvbjerg-Petersen criterion
    # Walk from finest to coarsest among eligible levels
    for k in eligible_indices[:-1]:
        nblocks_k, err_k = errors_with_nblocks[k]
        nblocks_k1, err_k1 = errors_with_nblocks[k + 1]

        # k+1 must also be eligible (>= 32 blocks)
        if nblocks_k1 < 32:
            continue

        # Uncertainty on the error estimates
        sigma_k = err_k / np.sqrt(2 * (nblocks_k - 1))
        sigma_k1 = err_k1 / np.sqrt(2 * (nblocks_k1 - 1))

        # Check if errors agree within combined uncertainty
        if abs(err_k - err_k1) <= sigma_k + sigma_k1:
            # Plateau found at level k
            return mean, float(err_k)

    # No plateau detected among eligible levels; fall back to max
    eligible_errors = [errors_with_nblocks[i][1] for i in eligible_indices]
    return mean, float(max(eligible_errors))


def cellpar_stats(cellpars: np.ndarray) -> dict[str, tuple[float, float]]:
    arr = np.asarray(cellpars, dtype=float)
    return {name: block_average(arr[:, i]) for i, name in enumerate(_NAMES)}
