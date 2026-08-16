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


# -- L1: the 32-63 sample band returned the plain naive standard error -----
#
# Only the raw level cleared the ">= 32 blocks" eligibility floor, so
# eligible_indices[:-1] was empty, the plateau loop never ran, and the
# fallback ("max over eligible levels") degenerated to the single unblocked
# value. Measured, err/naive averaged over 40 AR(1) seeds: L=31 -> 1.339,
# L=32..63 -> 1.0000 exactly (bit-identical to naive, for every seed), L=64
# -> 1.362. Adding one sample to a 31-point series made the reported
# uncertainty 28% SMALLER, and nothing in the band saw the correlation at
# all.
def _ratio(L, seed, phi=0.9):
    x = ar1(phi, L, seed)
    _, err = block_average(x)
    return err / (x.std(ddof=1) / np.sqrt(len(x)))


def test_block_average_sees_correlation_across_the_whole_32_to_63_band():
    for L in range(32, 64):
        for seed in (0, 42):
            r = _ratio(L, seed)
            assert r > 1.05, (
                f"L={L} seed={seed}: err/naive = {r:.4f} -- the band is "
                "reporting the unblocked naive error, which ignores "
                "autocorrelation entirely")


def test_block_average_error_does_not_shrink_when_samples_are_added():
    """The actual defect, stated as the invariant it violates: a scientific
    error bar must not fall off a cliff because one more sample arrived.
    Averaged over seeds to keep this about the estimator rather than one
    lucky draw (ar1() is prefix-stable, so the L=32 series really is the
    L=31 series plus one point)."""
    r31 = np.mean([_ratio(31, s) for s in range(40)])
    r32 = np.mean([_ratio(32, s) for s in range(40)])
    r63 = np.mean([_ratio(63, s) for s in range(40)])
    r64 = np.mean([_ratio(64, s) for s in range(40)])
    assert r32 >= r31, f"31 -> 32 samples: {r31:.4f} -> {r32:.4f}"
    assert r64 >= r63, f"63 -> 64 samples: {r63:.4f} -> {r64:.4f}"


def test_block_average_band_is_not_bit_identical_to_naive():
    """Sharpest statement of the old behaviour: every seed in the band
    returned EXACTLY the naive value, not merely a close one."""
    identical = [L for L in range(32, 64)
                 if abs(_ratio(L, 7) - 1.0) < 1e-12]
    assert not identical, f"still exactly naive at L={identical}"


def test_block_average_uncorrelated_band_stays_near_naive():
    """The other side: for genuinely uncorrelated data the estimator must
    stay close to naive in the same band -- the fix must not manufacture
    correlation where there is none."""
    for L in (32, 47, 63):
        r = np.mean([_ratio(L, s, phi=0.0) for s in range(40)])
        assert 0.8 < r < 1.5, f"L={L}: err/naive = {r:.4f} on white noise"
