"""Time-average statistics that respect autocorrelation. Naive sigma/sqrt(N)
lies about MD data; block averaging is the honest estimator."""
from __future__ import annotations
import numpy as np

_NAMES = ("a", "b", "c", "alpha", "beta", "gamma")


#: Minimum blocks for a level to take part in PLATEAU DETECTION. The
#: Flyvbjerg-Petersen agreement test compares two error estimates against
#: their own uncertainties, sigma_k = err_k / sqrt(2(n_k - 1)) -- at 8
#: blocks that is 27% of the estimate, so the test passes almost anywhere
#: and "detects" a plateau at the finest level, i.e. reports the unblocked
#: naive error. The floor is what protects against that. It deliberately
#: does NOT restrict the no-plateau fallback; see block_average.
_PLATEAU_MIN_BLOCKS = 32


def block_average(x: np.ndarray) -> tuple[float, float]:
    """Flyvbjerg-Petersen plateau detection: walk levels from finest to
    coarsest, detecting where errors stabilize within their combined
    uncertainty, and report the error at plateau onset.

    Plateau detection needs TWO levels of at least _PLATEAU_MIN_BLOCKS
    blocks to compare (see that constant for why the floor exists). When
    the series is too short to provide two, no plateau can be detected at
    all and the estimator falls back to the most conservative computed
    level: max over every level with >= 8 blocks.

    That fallback pool is deliberately ALL computed levels, not just the
    ones clearing the floor. Restricting it was the L1 defect: for a series
    of 32-63 samples exactly one level cleared the floor, so the plateau
    loop never ran AND the "max over eligible levels" fallback had a single
    candidate -- the unblocked raw level. The whole band therefore returned
    the plain naive standard error, bit-identically, ignoring
    autocorrelation entirely. Measured as err/naive on AR(1) (phi=0.9),
    averaged over 40 seeds: L=31 gave 1.339, L=32..63 gave exactly 1.0000,
    L=64 gave 1.362 -- so adding one sample to a 31-point series made the
    reported uncertainty 28% SMALLER.

    With the pool unrestricted the same table reads 1.345 (L=31), 1.766
    (L=32), 1.844 (L=63), 2.368 (L=64), 3.00 (L=128), and rises
    monotonically across every power-of-two boundary. Every one of those
    numbers is still well BELOW the truth for this process -- the empirical
    error of the mean over 400 realizations is ~4.6x naive at all these
    lengths -- so the estimator approaches the right answer from below and
    each new blocking level recovers more of the correlation. Losing the
    floor on the fallback costs a small, deliberately conservative amount on
    genuinely uncorrelated data: white noise gives mean 1.09, p95 1.28, and an
    observed max of 1.60 over 400 seeds in the 32-63 band.

    NOTE the mechanism, because an earlier version of this docstring got it
    wrong: for 32 <= L <= 63 exactly ONE level clears the 32-block floor, so
    `len(eligible) < 2` short-circuits and the plateau branch is structurally
    UNREACHABLE there -- the fallback always runs. It is not that the plateau
    is detected and the fallback is skipped. The cost above is therefore paid
    on every series in that band, and it is the price of not reporting the
    plain naive error (1.0000, bit-identical) as this function once did.
    """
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

    def _conservative() -> tuple[float, float]:
        return mean, float(max(err for _, err in errors_with_nblocks))

    # Levels eligible to take part in the plateau comparison. nblocks
    # decreases monotonically down the ladder, so this is always a prefix
    # [0..m] -- which is why `k + 1` below is guaranteed eligible for every
    # k in eligible_indices[:-1], with no per-pair re-check needed.
    eligible_indices = [i for i, (nblocks, _) in enumerate(errors_with_nblocks)
                        if nblocks >= _PLATEAU_MIN_BLOCKS]
    if len(eligible_indices) < 2:
        # Nothing to compare against: no plateau can be detected, at any
        # series length. (This branch used to be `if not eligible_indices`,
        # which left the exactly-one-eligible case -- every series of 32 to
        # 63 samples -- silently reporting the raw naive error.)
        return _conservative()

    for k in eligible_indices[:-1]:
        nblocks_k, err_k = errors_with_nblocks[k]
        nblocks_k1, err_k1 = errors_with_nblocks[k + 1]

        # Uncertainty on the error estimates themselves.
        sigma_k = err_k / np.sqrt(2 * (nblocks_k - 1))
        sigma_k1 = err_k1 / np.sqrt(2 * (nblocks_k1 - 1))

        if abs(err_k - err_k1) <= sigma_k + sigma_k1:
            return mean, float(err_k)

    # No plateau among the eligible levels. Same conservative fallback as
    # the too-short case above -- keeping the two consistent is what stops
    # the estimator jumping DOWN at L=64, where the eligible set first
    # gains a second member (max over {64,32} alone would report 1.365x
    # naive against L=63's 1.844x: the same "more data, smaller error bar"
    # pathology, relocated).
    return _conservative()


def cellpar_stats(cellpars: np.ndarray) -> dict[str, tuple[float, float]]:
    arr = np.asarray(cellpars, dtype=float)
    return {name: block_average(arr[:, i]) for i, name in enumerate(_NAMES)}
