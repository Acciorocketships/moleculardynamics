from pathlib import Path
import numpy as np
import pytest
import ase.io
from ase import Atoms
from ase.constraints import FixAtoms, FixCom
from xtal.dynamics import md
from xtal.guards import GuardConfig
from xtal.relax import relax

# Calibration issue (review round 1, deferred as its own follow-up task,
# NOT fixed here and guards.py is untouched): the default coordination
# guard (1.25x covalent-radius cutoff, "fail") trips on ~64% of individual
# thermal-MD steps for bulk fcc Cu at 300 K -- ordinary vibration nudges a
# *second-shell* neighbour a few hundredths of an Angstrom past the cutoff.
# The guard's real target (metal-ligand bonding in coordination compounds)
# is unaffected; this override only silences the false positive on this
# project's own bulk-metal test fixture, locally and explicitly, and
# changes nothing for real callers of md().
_BULK_CU_GUARD = GuardConfig(modes={"coordination": "off"})


def short_md(atoms, **kw):
    defaults = dict(ensemble="NVT", T=300.0, steps=300, warmup_steps=100,
                    sample_interval=50, seed=11, guard_config=_BULK_CU_GUARD)
    defaults.update(kw)
    return md(atoms, "emt", **defaults)


def test_nvt_runs_and_logs(cu):
    t = short_md(relax(cu, "emt"))
    assert t.ok
    s = t.scalars
    assert len(s) == 400                      # every step logged
    assert (s["stage"][:100] == 0).all()      # warmup flagged
    assert (s["stage"][100:] == 1).all()
    assert t.n_frames >= 6                    # sampled every 50
    assert t.summary["status"] == "completed"
    assert t.provenance["seed"] == 11


def test_seed_reproducibility(cu):
    r = relax(cu, "emt")
    t1 = short_md(r, name="a")
    t2 = short_md(r, name="b")
    assert np.allclose(t1.scalars["epot_ev"], t2.scalars["epot_ev"], atol=1e-10)


def test_nve_energy_conservation(cu):
    r = relax(cu, "emt")
    t = md(r, "emt", ensemble="NVE", T=300.0, steps=2000, warmup_steps=200,
           sample_interval=500, seed=3)
    s = t.scalars
    prod = s[s["stage"] == 1]
    etot = prod["epot_ev"] + prod["ekin_ev"]
    drift_per_atom = abs(etot[-1] - etot[0]) / t.provenance["natoms"]
    assert drift_per_atom < 1e-3              # < 1 meV/atom over 2 ps


def test_com_guard_trips_on_bulk_drift(cu):
    drifting = cu.copy()
    v = np.zeros((len(cu), 3))
    v[:, 0] = 0.5                              # coherent bulk motion, huge
    drifting.set_velocities(v)
    out = md(drifting, "emt", ensemble="NVE", T=300.0, steps=200,
             warmup_steps=0, sample_interval=50, seed=1, init_velocities=False)
    assert not out.ok and out.guard == "com_drift"


def test_walltime_stops_gracefully(cu):
    t = md(relax(cu, "emt"), "emt", ensemble="NVT", T=300.0, steps=100_000,
           warmup_steps=0, sample_interval=100, seed=5, max_walltime=1.0,
           guard_config=_BULK_CU_GUARD)
    assert t.ok
    assert t.summary["stopped_reason"] == "walltime"
    assert len(t.scalars) < 100_000


def test_warm_restart_from_last_frame(cu):
    t1 = short_md(relax(cu, "emt"))
    t2 = short_md(t1.last_atoms(), warmup_steps=0)
    assert t2.ok
    mean, _ = t2.temperature(equilibration=0.5)
    assert 100 < mean < 600                    # thermalized continuation


def test_positions_never_wrapped(cu):
    """Physics point: positions must never be wrapped during propagation.

    ASE's integrators do not fold positions back into the cell, but that
    must be verified rather than trusted -- nothing in this module may add
    wrapping either. A single isolated Cu atom (periodic images >> EMT's
    cutoff, so forces stay exactly zero) travels in a straight ballistic
    line at constant velocity; over 200 steps it covers far more than one
    cell length. If anything folded the coordinate back into [0, cell), the
    raw x position would land inside [0, 20) instead of past it.
    """
    lone = Atoms("Cu", positions=[[1.0, 10.0, 10.0]], cell=[20.0, 20.0, 20.0],
                 pbc=True)
    v = np.zeros((1, 3))
    v[0, 0] = 1.5                              # native ASE velocity units
    lone.set_velocities(v)
    cfg = GuardConfig(modes={"com_drift": "off"})  # single-atom COM == atom
                                                    # velocity by construction;
                                                    # irrelevant to this probe
    out = md(lone, "emt", ensemble="NVE", T=300.0, steps=200, warmup_steps=0,
             sample_interval=200, seed=1, init_velocities=False,
             guard_config=cfg)
    assert out.ok
    last = out.last_atoms()
    assert last.positions[0, 0] - 1.0 > 20.0


def test_scalars_survive_unexpected_exception(cu):
    """I1: logger.close() (flush buffered scalars + close the trajectory
    file) must run on ANY exit path, not just the two exception types md()
    explicitly handles (_GuardStop, _Stop).

    Originally reproduced with the module's own defaults: ensemble="NPT"
    was unimplemented and _make_npt raised NotImplementedError. Task 11
    implemented NPT for real, so that route no longer raises anything --
    md(cu, "emt") now runs a genuine (and, with default steps=50_000,
    slow) production simulation instead of failing fast. Reproduced
    instead with a deliberately invalid argument that still raises only
    *after* a full warmup phase has already run and computed real, valid
    physics: bulk_modulus_guess=None is untouched by md() itself and only
    reached inside _make_npt's pfactor = (ptime*FS)**2 *
    to_ase_pressure(bulk_modulus_guess), which _make_npt is called to
    build strictly after warmup completes (see md()'s production-setup
    block) -- so it raises TypeError (None * float) at exactly the same
    point in the control flow the original NotImplementedError did,
    without depending on any ensemble being unimplemented. steps=1 is
    passed explicitly and never actually reached (the TypeError fires
    before dyn.run() is ever called), but keeps this test's intent
    self-documenting rather than silently relying on a 50_000-step
    default. flush_every=1000 means none of the 50 warmup rows auto-flush
    mid-run, so without a try/finally around the run they would be held
    only in the in-memory buffer when the exception propagates --
    scalars.csv would be left holding just its header line, and 50 steps
    of already-computed data gone, contradicting the crash-safe partial
    record the module promises.
    """
    with pytest.raises(TypeError):
        md(cu, "emt", ensemble="NPT", steps=1, warmup_steps=50,
           sample_interval=1000, bulk_modulus_guess=None,
           guard_config=_BULK_CU_GUARD, name="i1test")
    run_dirs = sorted(Path("runs").glob("i1test-*"))
    assert run_dirs, "run directory should have been created"
    lines = (run_dirs[-1] / "scalars.csv").read_text().splitlines()
    assert len(lines) - 1 == 50   # header + all 50 buffered warmup rows


def test_guard_trip_does_not_duplicate_frame_and_honors_save_velocities(cu):
    """I2: when check_frame is what trips (as opposed to check_scalars),
    _Logger.__call__ must not write the offending frame a SECOND time --
    the sample-cadence write immediately above it in the same call already
    captured the identical state, since check_frame only inspects and never
    advances the dynamics. A duplicate write both inflates n_frames /
    corrupts last_atoms() and bypasses save_velocities, since that first,
    correct write is the only one that goes through the zeroing path.

    Forced deterministically (not dependent on thermal-noise luck):
    min_width_margin=2.0 makes the guard's own required width
    2*5.0 + 2.0 = 12 A, which exceeds cu's ~10.8 A cell (ensure_min_image's
    fixed 0.5 A margin at md() entry still passes, since that check is
    separate from the guard's configurable margin) -- so min_image trips on
    the very first sampled frame, every run, regardless of dynamics.
    """
    cfg = GuardConfig(min_width_margin=2.0)
    r = relax(cu, "emt")
    out = md(r, "emt", ensemble="NVE", T=300.0, steps=10, warmup_steps=0,
             sample_interval=5, seed=1, guard_config=cfg,
             save_velocities=False, name="i2test")
    assert not out.ok and out.guard == "min_image"
    with ase.io.Trajectory(out.run_dir.frames_traj) as traj:
        frames = list(traj)
    assert len(frames) == 1                            # not duplicated
    assert np.allclose(frames[0].get_momenta(), 0.0)    # save_velocities honored


def test_md_output_atoms_carry_no_fixcom(cu):
    """Review round 2: FixCom is md()'s own internal mechanism (holds the
    COM at zero once Stationary() zeroes it, init_velocities=True -- the
    default). It must never be user-visible state. Atoms.copy() and the
    trajectory round-trip both carry constraints forward, so unless every
    frame-writing and return path explicitly strips it, a completed run's
    own output comes back with an active FixCom attached.
    """
    t = short_md(relax(cu, "emt"))
    assert t.ok
    assert not any(isinstance(c, FixCom) for c in t.last_atoms().constraints)


def test_stale_fixcom_does_not_survive_into_next_call(cu):
    """The actual leak this finding was about, reproduced end to end: feed
    one md() run's output straight into a second md() call that supplies
    its own velocities (init_velocities=False, the warm-restart/chaining
    path). Without stripping FixCom at md()'s entry point, `last1` above
    still carries the FIRST run's FixCom; last1.set_velocities(v) routes
    through Atoms.set_momenta(..., apply_constraint=True) -> that stale
    constraint's adjust_momenta, which silently zeroes the injected 0.5
    coherent bulk velocity back to ~0 before the second md() call is even
    entered -- so the com_drift guard never sees anything to catch. This
    is exactly the failure mode Deviation B's fix (FixCom in md()) was
    supposed to prevent, reached through a different path (a stale
    constraint erasing the drift instead of a live one never being applied
    at all).
    """
    out1 = md(relax(cu, "emt"), "emt", ensemble="NVT", T=300.0, steps=50,
              warmup_steps=0, sample_interval=50, seed=1,
              guard_config=_BULK_CU_GUARD, name="leak1")
    assert out1.ok
    last1 = out1.last_atoms()
    v = np.zeros((len(last1), 3))
    v[:, 0] = 0.5                              # coherent bulk motion, huge
    last1.set_velocities(v)
    out2 = md(last1, "emt", ensemble="NVE", T=300.0, steps=200,
              warmup_steps=0, sample_interval=50, seed=1, init_velocities=False,
              guard_config=_BULK_CU_GUARD, name="leak2")
    assert not out2.ok and out2.guard == "com_drift"


def test_user_constraint_survives_md_call(cu):
    """Guard against over-broad stripping in the opposite direction:
    without_fixcom() (and md()'s own FixCom attachment, which must APPEND
    rather than replace via set_constraint()) must filter by type, never
    blanket-clear. FixAtoms is a convenient, unrelated constraint that has
    nothing to do with FixCom and must come back unchanged.
    """
    x = cu.copy()
    x.set_constraint(FixAtoms(indices=[0, 1, 2]))
    t = short_md(x, warmup_steps=0, steps=20, sample_interval=20)
    assert t.ok
    fixed = [c for c in t.last_atoms().constraints if isinstance(c, FixAtoms)]
    assert len(fixed) == 1
    assert list(fixed[0].index) == [0, 1, 2]
