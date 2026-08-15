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


def test_block_average_short_series_l16_exceeds_naive():
    """Short series (L=16) must return error > naive value for AR(1) data."""
    x = ar1(0.9, 16, seed=42)
    mean, err = block_average(x)
    naive = x.std(ddof=1) / np.sqrt(len(x))
    # With autocorrelation, blocking should inflate error above naive
    assert err > naive, f"Short series regression: err={err:.6f} not > naive={naive:.6f}"


def test_block_average_short_series_l24_exceeds_naive():
    """Short series (L=24) must return error > naive value for AR(1) data."""
    x = ar1(0.9, 24, seed=42)
    mean, err = block_average(x)
    naive = x.std(ddof=1) / np.sqrt(len(x))
    assert err > naive, f"Short series regression: err={err:.6f} not > naive={naive:.6f}"


def test_block_average_short_series_l31_exceeds_naive():
    """Short series (L=31) must return error > naive value for AR(1) data."""
    x = ar1(0.9, 31, seed=42)
    mean, err = block_average(x)
    naive = x.std(ddof=1) / np.sqrt(len(x))
    assert err > naive, f"Short series regression: err={err:.6f} not > naive={naive:.6f}"


def test_block_average_ar1_detects_plateau():
    """AR(1) data should land on plateau, not on noisy tail."""
    x = ar1(0.9, 20000, seed=1)
    mean, err = block_average(x)

    naive = x.std(ddof=1) / np.sqrt(len(x))
    true = naive * np.sqrt((1 + 0.9) / (1 - 0.9))

    # Should detect correlation
    assert err > 2.0 * naive
    # Should land on actual plateau (~0.0646), not noise outlier (0.0781)
    # Expected plateau detection at n=312 level (ratio ~0.936x theory)
    assert 0.85 * true < err < 1.0 * true
