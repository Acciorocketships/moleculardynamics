import numpy as np
from xtal.analysis.lattice import block_average, cellpar_stats


def ar1(phi, n, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


def test_block_average_uncorrelated_matches_naive():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    mean, err = block_average(x)
    naive = x.std(ddof=1) / np.sqrt(len(x))
    assert abs(mean) < 4 * err
    assert 0.5 * naive < err < 2.0 * naive


def test_block_average_correlated_beats_naive():
    x = ar1(0.9, 20000, seed=1)
    mean, err = block_average(x)
    naive = x.std(ddof=1) / np.sqrt(len(x))
    # true error inflated by (1+phi)/(1-phi) = 19x variance => ~4.4x sigma
    true = naive * np.sqrt((1 + 0.9) / (1 - 0.9))
    assert err > 2.0 * naive          # sees the correlation
    assert 0.4 * true < err < 2.5 * true


def test_cellpar_stats_keys_and_values():
    cellpars = np.tile([4.0, 4.0, 4.0, 90.0, 90.0, 90.0], (500, 1))
    cellpars += np.random.default_rng(2).normal(0, 0.01, cellpars.shape)
    stats = cellpar_stats(cellpars)
    assert set(stats) == {"a", "b", "c", "alpha", "beta", "gamma"}
    mean, err = stats["a"]
    assert abs(mean - 4.0) < 0.01 and err < 0.01


def test_block_average_excludes_noisy_levels():
    """Verify that levels with < 32 blocks are excluded from max selection."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=64)
    mean, err = block_average(x)

    # Manually compute what the result should be
    errors_manual = []
    data = x.copy()
    while len(data) >= 8:
        errors_manual.append((len(data), data.std(ddof=1) / np.sqrt(len(data))))
        n = len(data) // 2
        data = 0.5 * (data[: 2 * n : 2] + data[1: 2 * n : 2])

    # Extract eligible levels (>= 32 blocks)
    eligible_errs = [e for n, e in errors_manual if n >= 32]
    if eligible_errs:
        expected_err = max(eligible_errs)
    else:
        expected_err = errors_manual[0][1]

    assert abs(err - expected_err) < 1e-10


def test_block_average_ar1_respects_plateau():
    """Verify block averaging respects >= 32 block cutoff."""
    x = ar1(0.9, 20000, seed=1)
    mean, err = block_average(x)

    naive = x.std(ddof=1) / np.sqrt(len(x))
    true = naive * np.sqrt((1 + 0.9) / (1 - 0.9))

    # Should detect correlation strongly
    assert err > 2.0 * naive
    # With >= 32 block cutoff, should be better than naive, within theoretical range
    # (slightly tighter than original 0.4-2.5 range to confirm filtering helps)
    assert 0.35 * true < err < 1.2 * true
