from pathlib import Path
import numpy as np
import pytest
import ase.io
from xtal.analysis.expansion import fit_alpha, thermal_expansion, ExpansionResult
from xtal.guards import GuardConfig
from xtal.results import RunDir, Trajectory

# Calibration issue (same pre-existing, already-diagnosed problem documented
# at the top of tests/test_dynamics.py as _BULK_CU_GUARD and reused verbatim
# in tests/test_npt.py): the default coordination guard counts METAL-METAL
# contacts, so on bulk Cu ordinary thermal vibration nudges a second-shell
# neighbour past its 1.25x-covalent-radius cutoff and trips it -- during
# warmup, regardless of ensemble, on ~64% of individual steps for fcc Cu at
# 300 K. Unrelated to thermal_expansion() itself; this override only
# silences that known false positive on this project's own bulk-metal test
# fixture, locally and per-call, exactly like the two existing precedents.
# xtal/guards.py is untouched and no guard default changes.
_BULK_CU_GUARD = GuardConfig(modes={"coordination": "off"})


def test_fit_alpha_recovers_known_slope():
    Ts = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    a0, slope = 4.0, 4.0e-5            # alpha = slope/a(300) = 1e-5 /K
    rng = np.random.default_rng(0)
    means = a0 + slope * (Ts - 300) + rng.normal(0, 1e-4, Ts.size)
    errs = np.full(Ts.size, 1e-4)
    alpha, alpha_err, chi2 = fit_alpha(Ts, means, errs)
    assert alpha == pytest.approx(1.0e-5, rel=0.15)
    assert alpha_err < 5e-6
    assert chi2 < 5


def test_fit_alpha_flags_nonlinearity():
    Ts = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    means = 4.0 + 1e-8 * (Ts - 300) ** 2 * 50   # strongly quadratic
    errs = np.full(Ts.size, 1e-5)
    _, _, chi2 = fit_alpha(Ts, means, errs)
    assert chi2 > 4


def test_thermal_expansion_chain_completes(cu):
    res = thermal_expansion(
        cu, "emt", temperatures=(200.0, 400.0),
        md_kwargs=dict(ensemble="NVT", steps=200, warmup_steps=100,
                       sample_interval=50, seed=6, guard_config=_BULK_CU_GUARD))
    assert isinstance(res, ExpansionResult)
    assert res.failure is None
    assert set(res.stats) == {200.0, 400.0}
    assert res.alphas == {}            # <3 points: fit skipped, data kept
    assert len(res.run_dirs) == 2

    # Chaining evidence (real, on-disk, not mocked): the SECOND run's
    # recorded input structure (input.extxyz, written by md() before any
    # dynamics step) must match the FIRST run's FINAL frame -- proving each
    # temperature genuinely starts from the previous temperature's last
    # frame, not from the original relaxed structure restarted cold every
    # time. Compared in fractional coordinates, minimum-imaged: md() re-runs
    # every input through structure.standard_cell(), which wraps scaled
    # positions into [0, 1) -- an atom that drifted past a cell face during
    # the first run's production legitimately reappears on the opposite
    # face in the second run's recorded input.extxyz, which is a periodic
    # identity, not a mismatch, so a raw Cartesian allclose is the wrong
    # comparison here.
    first_traj = Trajectory(RunDir(Path(res.run_dirs[0])))
    last_of_first = first_traj.last_atoms()
    second_input = ase.io.read(Path(res.run_dirs[1]) / "input.extxyz")
    assert np.allclose(last_of_first.cell[:], second_input.cell[:], atol=1e-6)
    frac_diff = (last_of_first.get_scaled_positions(wrap=False)
                - second_input.get_scaled_positions(wrap=False))
    frac_diff = (frac_diff + 0.5) % 1.0 - 0.5      # minimum-image, fractional
    cart_diff = frac_diff @ last_of_first.cell[:]
    assert np.abs(cart_diff).max() < 1e-6


def test_thermal_expansion_partial_on_failure(cu):
    # impossible volume threshold => first MD point trips the guard. NPT
    # (not NVT, unlike the brief's illustrative sketch): under NVT the cell
    # is exactly fixed the entire run (no barostat touches it at all), so
    # |V/V0 - 1| is bit-identically 0.0 every step and volume_drift can
    # never fire regardless of how tight the threshold is -- confirmed
    # empirically (the sketch's NVT version ran clean to completion instead
    # of tripping). NPT actually lets the cell respond, so the impossible
    # 1e-12 threshold reliably trips on the very first production step.
    res = thermal_expansion(
        cu, "emt", temperatures=(200.0, 300.0, 400.0),
        md_kwargs=dict(ensemble="NPT", steps=200, warmup_steps=50,
                       sample_interval=50, seed=6, bulk_modulus_guess=140.0,
                       guard_config=GuardConfig(volume_drift=1e-12,
                                                modes={"coordination": "off"})))
    assert res.failure is not None
    assert res.failure.guard == "volume_drift"
    assert len(res.stats) < 3


def test_thermal_expansion_full_chain_populates_fit(cu):
    # 100 production steps at sample_interval=1 give 100 frames; after the
    # 20% equilibration cut, 80 remain per temperature -- deliberately kept
    # ABOVE block_average's known gap for series of length 32-63 (see
    # xtal/analysis/lattice.py: in that band it silently falls back to the
    # plain naive standard error instead of a genuine blocked/plateau
    # estimate). This keeps the alpha uncertainties this test exercises the
    # real (Flyvbjerg-Petersen) estimator, not the understated stand-in.
    # NPT (not NVT) is used deliberately: thermal expansion has no signal at
    # all under NVT (the cell is exactly fixed all run, every ensemble), so
    # only a constant-pressure ensemble lets a,b,c genuinely respond to T.
    res = thermal_expansion(
        cu, "emt", temperatures=(200.0, 300.0, 400.0),
        md_kwargs=dict(ensemble="NPT", steps=100, warmup_steps=50,
                       sample_interval=1, seed=7, bulk_modulus_guess=140.0,
                       guard_config=_BULK_CU_GUARD))
    assert res.failure is None, getattr(res.failure, "message", None)
    assert set(res.stats) == {200.0, 300.0, 400.0}
    # >=3 valid points => the fit actually ran, for every axis + volume.
    assert set(res.alphas) == {"a", "b", "c"}
    assert set(res.nonlinear) == {"a", "b", "c"}
    assert res.alpha_volumetric is not None
    for alpha, err in res.alphas.values():
        assert np.isfinite(alpha) and np.isfinite(err)
    av, averr = res.alpha_volumetric
    assert np.isfinite(av) and np.isfinite(averr)


# -- pure orchestration tests: relax() and dynamics.md() are replaced with
# deterministic fakes so these run instantly and prove exactly one thing
# each, isolated from real physics / guard flakiness. thermal_expansion()
# imports md lazily (`from ..dynamics import md`, INSIDE the function) so
# patching the xtal.dynamics module attribute -- not
# xtal.analysis.expansion's namespace -- is what actually takes effect.

class _Tagged:
    """Stand-in for both a RunResult (first md() call) and an Atoms (every
    later call): whatever thermal_expansion() passes in as `x`, all this
    test cares about is being able to read back an identifying tag."""
    def __init__(self, tag):
        self.tag = tag
        self.ok = True


class _FakeTraj:
    def __init__(self, tag, path):
        self.ok = True
        self.run_dir = RunDir(path)
        self._tag = tag

    def lattice_parameters(self, equilibration=0.2):
        return {ax: (1.0, 0.01) for ax in ("a", "b", "c", "alpha", "beta", "gamma")}

    def volume(self, equilibration=0.2):
        return (1.0, 0.01)

    def last_atoms(self):
        return _Tagged(self._tag)


class _FakeFailure:
    ok = False
    guard = "fake_guard"


def test_thermal_expansion_chains_from_previous_frame(monkeypatch, tmp_path):
    calls = []

    def fake_relax(x, model, **kw):
        return _Tagged("relaxed")

    def fake_md(x, model, *, T, **kw):
        calls.append((T, x.tag))
        d = tmp_path / f"run-{T}"
        d.mkdir()
        return _FakeTraj(f"T{T}", d)

    monkeypatch.setattr("xtal.analysis.expansion.relax", fake_relax)
    monkeypatch.setattr("xtal.dynamics.md", fake_md)

    res = thermal_expansion("ignored", "fakemodel", temperatures=(200.0, 300.0, 400.0))

    assert res.failure is None
    assert [T for T, _ in calls] == [200.0, 300.0, 400.0]
    # Each call's input tag is the PREVIOUS call's OUTPUT tag -- e.g. the
    # T=300 call is fed "T200.0", not "relaxed" again -- direct proof that
    # chaining genuinely happens rather than restarting cold from the
    # relaxed structure at every temperature.
    assert [tag for _, tag in calls] == ["relaxed", "T200.0", "T300.0"]


def test_thermal_expansion_failure_preserves_earlier_stats(monkeypatch, tmp_path):
    def fake_relax(x, model, **kw):
        return _Tagged("relaxed")

    def fake_md(x, model, *, T, **kw):
        if T == 300.0:
            return _FakeFailure()
        d = tmp_path / f"run-{T}"
        d.mkdir()
        return _FakeTraj(f"T{T}", d)

    monkeypatch.setattr("xtal.analysis.expansion.relax", fake_relax)
    monkeypatch.setattr("xtal.dynamics.md", fake_md)

    res = thermal_expansion("ignored", "fakemodel", temperatures=(200.0, 300.0, 400.0))

    assert res.failure is not None and res.failure.guard == "fake_guard"
    # The 200K point succeeded before the 300K failure -- it must survive,
    # not be discarded because a LATER point in the chain failed.
    assert set(res.stats) == {200.0}
    assert len(res.run_dirs) == 1
    assert 400.0 not in res.stats          # loop aborted, never reached 400K


def test_thermal_expansion_returns_immediately_on_relax_failure(monkeypatch):
    """The lines-45-47 early-return branch (relax() itself fails): md() must
    never be called, and the returned ExpansionResult must carry the
    relax() failure with no stats/run_dirs collected at all."""
    def fake_relax(x, model, **kw):
        return _FakeFailure()

    def fake_md(x, model, *, T, **kw):
        pytest.fail("md() must not be called when relax() itself already failed")

    monkeypatch.setattr("xtal.analysis.expansion.relax", fake_relax)
    monkeypatch.setattr("xtal.dynamics.md", fake_md)

    res = thermal_expansion("ignored", "fakemodel", temperatures=(200.0, 300.0, 400.0))

    assert res.failure is not None and res.failure.guard == "fake_guard"
    assert res.stats == {}
    assert res.run_dirs == []


# -- NaN-error regression coverage (review round 1 CRITICAL finding) --------
#
# block_average() (xtal/analysis/lattice.py) returns (mean, nan) whenever
# fewer than 8 samples survive the equilibration cut -- its
# `while len(data) >= 8` loop never runs, so `errors_with_nblocks` stays
# empty. Before the fix, thermal_expansion() only ever floored that error
# with `max(err, 1e-12)`: `max(nan, 1e-12) is nan` (confirmed interactively:
# NaN comparisons are always False, so max() keeps its first argument), so
# the NaN reached `w = 1.0 / errors` inside fit_alpha() unfiltered and
# crashed `np.polyfit`'s SVD -- uncaught, so thermal_expansion() never
# returned an ExpansionResult at all. Reached here via the same mocked
# relax()/dynamics.md() harness as the tests above (per review guidance) --
# a fake Trajectory can report a NaN error directly, without needing to
# reproduce block_average's exact <8-sample real-MD trigger condition.

class _StatsTraj:
    """Like _FakeTraj, but the (mean, error) pair for every cellpar axis
    and for volume is supplied explicitly per fake run, instead of a single
    fixed value shared by every temperature -- lets a test build a chain
    where SOME temperatures report a clean finite error and others report
    NaN (block_average's real fallback for a too-short production slice)."""
    def __init__(self, path, cellpar_stats, volume_stats, tag):
        self.ok = True
        self.run_dir = RunDir(path)
        self._cellpar_stats = cellpar_stats
        self._volume_stats = volume_stats
        self._tag = tag

    def lattice_parameters(self, equilibration=0.2):
        return self._cellpar_stats

    def volume(self, equilibration=0.2):
        return self._volume_stats

    def last_atoms(self):
        return _Tagged(self._tag)


def test_fit_alpha_rejects_fewer_than_three_points():
    # Matched on message, not just type: numpy.linalg.LinAlgError (what an
    # unguarded call crashes with further downstream, e.g. on a NaN weight)
    # is ITSELF a ValueError subclass (confirmed:
    # numpy.linalg.LinAlgError.__mro__ includes ValueError), so a bare
    # `pytest.raises(ValueError)` would pass just as "well" on the SVD
    # crash the reviewer flagged as the actual problem. The message match
    # is what actually distinguishes "fit_alpha validated its own input and
    # raised a comprehensible error" from "fit_alpha let numpy's internals
    # blow up and that exception happened to subclass ValueError."
    with pytest.raises(ValueError, match=r"at least 3"):
        fit_alpha([100.0, 200.0], [3.60, 3.61], [0.001, 0.001])


def test_fit_alpha_rejects_nan_mean():
    with pytest.raises(ValueError, match=r"(?i)non-finite mean"):
        fit_alpha([100.0, 200.0, 300.0], [3.60, float("nan"), 3.62],
                 [0.001, 0.001, 0.001])


def test_fit_alpha_rejects_nan_error():
    with pytest.raises(ValueError, match=r"(?i)non-finite error"):
        fit_alpha([100.0, 200.0, 300.0], [3.60, 3.61, 3.62],
                 [0.001, float("nan"), 0.001])


def test_thermal_expansion_drops_nan_points_and_records_excluded(monkeypatch, tmp_path):
    """A 4-temperature series where exactly one point (300K) reports a NaN
    error on every axis and on volume -- everything else clean. Must NOT
    raise; must fit the surviving 3 points; must name 300.0 as excluded."""
    a0, slope = 3.6, 4.0e-5

    def fake_relax(x, model, **kw):
        return _Tagged("relaxed")

    def fake_md(x, model, *, T, **kw):
        d = tmp_path / f"run-{T}"
        d.mkdir()
        nan = (T == 300.0)
        err = float("nan") if nan else 0.001
        verr = float("nan") if nan else 0.01
        a_val = a0 + slope * (T - 300.0)
        cellpars = {ax: (a_val, err) for ax in ("a", "b", "c", "alpha", "beta", "gamma")}
        vol = (a_val ** 3, verr)
        return _StatsTraj(d, cellpars, vol, f"T{T}")

    monkeypatch.setattr("xtal.analysis.expansion.relax", fake_relax)
    monkeypatch.setattr("xtal.dynamics.md", fake_md)

    res = thermal_expansion("ignored", "fakemodel",
                            temperatures=(100.0, 200.0, 300.0, 400.0))

    assert res.failure is None
    assert set(res.stats) == {100.0, 200.0, 300.0, 400.0}   # every point kept in stats
    assert set(res.alphas) == {"a", "b", "c"}                # fit ran on the 3 clean points
    for alpha, err in res.alphas.values():
        assert np.isfinite(alpha) and np.isfinite(err)
    assert res.alpha_volumetric is not None
    assert np.isfinite(res.alpha_volumetric[0]) and np.isfinite(res.alpha_volumetric[1])
    for axis in ("a", "b", "c", "volume"):
        assert res.excluded[axis] == [300.0]


def test_thermal_expansion_skips_axis_fit_when_too_few_reliable_points(monkeypatch, tmp_path):
    """3 temperatures, only the middle one (300K) has a finite error -- 1
    reliable point is below fit_alpha's >=3 floor, so the axis (and volume)
    fit must be skipped, NOT attempted with a floored/garbage weight. stats
    stay populated for all 3 temperatures regardless."""
    def fake_relax(x, model, **kw):
        return _Tagged("relaxed")

    def fake_md(x, model, *, T, **kw):
        d = tmp_path / f"run-{T}"
        d.mkdir()
        nan = (T != 300.0)
        err = float("nan") if nan else 0.001
        cellpars = {ax: (3.6, err) for ax in ("a", "b", "c", "alpha", "beta", "gamma")}
        vol = (3.6 ** 3, err)
        return _StatsTraj(d, cellpars, vol, f"T{T}")

    monkeypatch.setattr("xtal.analysis.expansion.relax", fake_relax)
    monkeypatch.setattr("xtal.dynamics.md", fake_md)

    res = thermal_expansion("ignored", "fakemodel", temperatures=(200.0, 300.0, 400.0))

    assert res.failure is None
    assert set(res.stats) == {200.0, 300.0, 400.0}     # every point still recorded
    assert res.alphas == {}                             # only 1/3 reliable -- fit skipped
    assert res.nonlinear == {}
    assert res.alpha_volumetric is None
    for axis in ("a", "b", "c", "volume"):
        assert set(res.excluded[axis]) == {200.0, 400.0}
