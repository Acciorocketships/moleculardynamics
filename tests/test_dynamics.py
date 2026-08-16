import json
from pathlib import Path
import numpy as np
import pytest
import ase.io
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms, FixCom
import xtal.dynamics as dynamics_mod
from xtal.dynamics import md
from xtal.guards import GuardConfig
from xtal.relax import relax


def short_md(atoms, **kw):
    defaults = dict(ensemble="NVT", T=300.0, steps=300, warmup_steps=100,
                    sample_interval=50, seed=11)
    defaults.update(kw)
    return md(atoms, "emt", **defaults)


class _ZeroForceCalculator(Calculator):
    """Deterministic, dependency-free stand-in for a real potential: always
    reports zero energy/forces/stress regardless of atomic positions. Lets
    a test drive a REAL ase.md.verlet.VelocityVerlet integrator through a
    known ballistic trajectory (an atom given an initial velocity coasts in
    a straight line at constant speed, exactly like the existing
    test_positions_never_wrapped fixture above -- zero net force there too,
    just via EMT's near-zero interaction at long range rather than a fake
    calculator) without needing any actual chemistry package -- this
    project's only installed calculator (EMT) is elemental-metal-only and
    has no parameters for O, so there is no way to build a genuine
    metal-ligand system with it at all.
    """
    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=("energy", "forces"),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        n = len(atoms)
        self.results = {"energy": 0.0, "forces": np.zeros((n, 3)),
                        "stress": np.zeros(6)}


def test_coordination_guard_armed_survives_full_run(cu):
    """The measured false positive this task fixes: with the coordination
    guard fully armed at its 'fail' default (no override), an ordinary NVT
    run on bulk fcc Cu at 300 K must complete rather than spuriously trip.
    Before the fix this guard fired on ~64% of individual thermal-vibration
    steps for this exact fixture. Asserting merely "no exception" would be
    too weak -- guard trips are RETURNED, never raised -- so t.ok (and the
    "completed" status) is the actual proof the run reached its end
    uninterrupted rather than being cut short by a guard trip.
    """
    t = md(relax(cu, "emt"), "emt", ensemble="NVT", T=300.0, steps=300,
           warmup_steps=100, sample_interval=50, seed=11)
    assert t.ok, getattr(t, "message", "")
    assert t.summary["status"] == "completed"


def test_coordination_guard_catches_change_in_unsampled_tail(tmp_path, monkeypatch):
    """Review round 2, Important 2: check_frame previously only ran at
    sample_interval cadence (see _Logger.__call__), so a coordination
    change appearing ONLY after the last sampled frame was silently
    invisible -- verified before this fix: md(steps=120,
    sample_interval=50) called check_frame at production steps 50 and 100
    only, never at the true final step 120.

    A synthetic Cu-O "molecule" (O given a constant ballistic velocity via
    _ZeroForceCalculator, Cu stationary, NVE) is calibrated so the Cu-O
    distance clears the 2.475 A coordination cutoff (1.25 x the Cu+O
    covalent radius sum) only between production steps 100 and 120: 2.00 A
    at step 50, 2.41 A at step 100 (both still bonded -- coordination
    unchanged, no trip at either sampled check), 2.57 A at step 120 (bond
    broken) -- a real, permanent change that, before this fix, no
    check_frame call would ever see.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dynamics_mod, "get_calculator",
                        lambda *a, **kw: _ZeroForceCalculator())
    atoms = Atoms("CuO", positions=[[10.0, 10.0, 10.0], [11.6, 10.0, 10.0]],
                 cell=[20.0, 20.0, 20.0], pbc=True)
    v = np.zeros((2, 3))
    v[1, 0] = 0.082
    atoms.set_velocities(v)
    cfg = GuardConfig(modes={"com_drift": "off"})  # single ballistic atom;
                                                    # irrelevant to this probe
    out = md(atoms, "emt", ensemble="NVE", T=300.0, steps=120,
             warmup_steps=0, sample_interval=50, seed=1,
             init_velocities=False, guard_config=cfg)
    assert not out.ok, "a real, tail-only ligand loss must be reported"
    assert out.guard == "coordination"
    assert out.step == 120


def test_coordination_guard_final_trip_persists_offending_frame_to_disk(tmp_path, monkeypatch):
    """Review round 3: the post-loop final check lives outside
    _Logger.__call__, which was historically the only place frames were
    ever written -- and __call__ always persists the offending frame
    before raising (I2 /
    test_guard_trip_does_not_duplicate_frame_and_honors_save_velocities),
    so an in-run trip's on-disk record always matches what it reports. The
    final check had no such treatment: it could report a trip while
    frames.traj silently stopped one sample_interval short of the actual
    offending geometry.

    Same tail scenario as test_coordination_guard_catches_change_in_
    unsampled_tail (steps=120, sample_interval=50, Cu-O distance 2.00 A at
    step 50, 2.41 A at step 100 -- both still bonded and sampled normally
    -- 2.57 A at the true final step 120, unbonded). frames.traj must end
    with THAT geometry (matching RunFailure.atoms exactly), and frame
    count must be exactly 3 (50, 100, and the new final frame) -- not 2
    (frame missing) and not 4 (duplicated).
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dynamics_mod, "get_calculator",
                        lambda *a, **kw: _ZeroForceCalculator())
    atoms = Atoms("CuO", positions=[[10.0, 10.0, 10.0], [11.6, 10.0, 10.0]],
                 cell=[20.0, 20.0, 20.0], pbc=True)
    v = np.zeros((2, 3))
    v[1, 0] = 0.082
    atoms.set_velocities(v)
    cfg = GuardConfig(modes={"com_drift": "off"})
    out = md(atoms, "emt", ensemble="NVE", T=300.0, steps=120,
             warmup_steps=0, sample_interval=50, seed=1,
             init_velocities=False, guard_config=cfg)
    assert not out.ok and out.guard == "coordination"
    with ase.io.Trajectory(out.run_dir.frames_traj) as traj:
        frames = list(traj)
    assert len(frames) == 3, f"expected 3 frames (50, 100, final@120), got {len(frames)}"
    last_dist = np.linalg.norm(frames[-1].positions[1] - frames[-1].positions[0])
    offending_dist = np.linalg.norm(out.atoms.positions[1] - out.atoms.positions[0])
    assert abs(last_dist - offending_dist) < 1e-9, \
        f"on-disk last frame ({last_dist:.4f} A) must match RunFailure.atoms ({offending_dist:.4f} A)"
    assert last_dist > 2.475, \
        "the persisted final frame must be the UNBONDED (offending) geometry, not the stale step-100 one"


def test_coordination_guard_final_trip_does_not_duplicate_already_written_frame(tmp_path, monkeypatch):
    """Review round 3 (the converse direction): when the true final
    production step lands exactly on a sample_interval multiple, a frame
    for that geometry was ALREADY written by the normal periodic-cadence
    path (unconditionally, before that same call's own check_frame ever
    ran) before the post-loop final check even runs -- persisting it again
    would silently duplicate that exact frame.

    Calibrated so the ligand loss becomes visible exactly at that boundary
    step (steps=100, sample_interval=50 -- 100 is both the true final
    production step and a sample_interval multiple): bonded at step 50
    (2.14 A), unbonded at step 100 (2.68 A). The periodic in-run check at
    step 100 already wrote this geometry as an ordinary sampled frame and
    did not itself trip (a single fresh observation is below the default
    persistence=2); the post-loop final check then re-evaluates the
    IDENTICAL step/geometry and DOES trip (persistence=1 override), but
    must recognize the frame already exists rather than writing a second
    copy of it.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dynamics_mod, "get_calculator",
                        lambda *a, **kw: _ZeroForceCalculator())
    atoms = Atoms("CuO", positions=[[10.0, 10.0, 10.0], [11.6, 10.0, 10.0]],
                 cell=[20.0, 20.0, 20.0], pbc=True)
    v = np.zeros((2, 3))
    v[1, 0] = 0.11
    atoms.set_velocities(v)
    cfg = GuardConfig(modes={"com_drift": "off"})
    out = md(atoms, "emt", ensemble="NVE", T=300.0, steps=100,
             warmup_steps=0, sample_interval=50, seed=1,
             init_velocities=False, guard_config=cfg)
    assert not out.ok and out.guard == "coordination"
    assert out.step == 100
    with ase.io.Trajectory(out.run_dir.frames_traj) as traj:
        frames = list(traj)
    assert len(frames) == 2, f"expected 2 frames (50, 100 -- no duplicate), got {len(frames)}"
    last_dist = np.linalg.norm(frames[-1].positions[1] - frames[-1].positions[0])
    offending_dist = np.linalg.norm(out.atoms.positions[1] - out.atoms.positions[0])
    assert abs(last_dist - offending_dist) < 1e-9


def test_coordination_guard_final_check_does_not_alter_frames_on_clean_completion(cu):
    """Negative case (review round 3): a normally-completed run, where
    nothing ever trips, must end up with EXACTLY the frames
    sample_interval cadence alone produces -- the new mandatory final
    check must never silently append an extra frame just because it ran.
    400 total steps (100 warmup + 300 production) at sample_interval=50
    -> frames at steps 50,100,...,400 -> exactly 8, matching
    without_fixcom's ordinary cadence with no final-check involvement at
    all (400 is itself a sample_interval multiple, so even if this test's
    calibration coincided with a boundary case, the "already written"
    guard would still keep the count at 8, not 9).
    """
    t = md(relax(cu, "emt"), "emt", ensemble="NVT", T=300.0, steps=300,
           warmup_steps=100, sample_interval=50, seed=11)
    assert t.ok, getattr(t, "message", "")
    assert t.n_frames == 8
    with ase.io.Trajectory(t.run_dir.frames_traj) as traj:
        frames = list(traj)
    assert len(frames) == 8


def test_coordination_guard_wiring_uses_persistence_override_only_on_final_call(cu, monkeypatch):
    """Review round 2, Important 2 (the wiring itself): capture every
    check_frame call md() makes via a spy on GuardEngine.check_frame and
    assert only the LAST one (the mandatory post-loop final check) passes
    coordination_persistence=1 -- every periodic sampled-frame call must
    pass None (the engine's own configured default). Mirrors
    test_relax.py's equivalent wiring test for relax()'s final check.
    """
    from xtal.guards import GuardEngine
    r = relax(cu, "emt")  # BEFORE the spy: relax() also uses GuardEngine.
                          # check_frame internally, and the class-level
                          # patch below would otherwise capture ITS calls
                          # too (confirmed empirically), conflating two
                          # separate call sequences.
    calls = []
    original = GuardEngine.check_frame

    def spy(self, step, atoms, *, coordination_persistence=None):
        calls.append((step, coordination_persistence))
        return original(self, step, atoms,
                        coordination_persistence=coordination_persistence)

    monkeypatch.setattr(GuardEngine, "check_frame", spy)
    out = md(r, "emt", ensemble="NVT", T=300.0, steps=30,
             warmup_steps=0, sample_interval=10, seed=1)
    assert out.ok, getattr(out, "message", "")
    assert calls, "check_frame should have been called at least once"
    *periodic_calls, final_call = calls
    assert final_call[1] == 1, f"final check_frame call must override persistence to 1, got {calls}"
    assert all(p is None for _, p in periodic_calls), \
        f"only the guaranteed final check should override persistence, got {calls}"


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
           warmup_steps=0, sample_interval=100, seed=5, max_walltime=1.0)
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
           sample_interval=1000, bulk_modulus_guess=None, name="i1test")
    run_dirs = sorted(Path("runs").glob("i1test-*"))
    assert run_dirs, "run directory should have been created"
    lines = (run_dirs[-1] / "scalars.csv").read_text().splitlines()
    assert len(lines) - 1 == 50   # header + all 50 buffered warmup rows


def test_guard_trip_does_not_duplicate_frame_and_honors_save_velocities(tmp_path, monkeypatch):
    """I2: when check_frame is what trips (as opposed to check_scalars),
    _Logger.__call__ must not write the offending frame a SECOND time --
    the sample-cadence write immediately above it in the same call already
    captured the identical state, since check_frame only inspects and never
    advances the dynamics. A duplicate write both inflates n_frames /
    corrupts last_atoms() and bypasses save_velocities, since that first,
    correct write is the only one that goes through the zeroing path.

    Forced deterministically via close_contact rather than min_image (which
    this test used before md()'s entry check honoured the caller's
    GuardConfig.min_width_margin -- see
    test_md_entry_check_honours_caller_min_width_margin): now that the
    entry check and check_frame agree on the exact same margin, a structure
    that clears the entry check can never trip min_image in check_frame
    later either, so min_image can no longer serve as this test's forcing
    mechanism.

    Two Cu atoms 0.3 A apart (well under the close_contact threshold) in an
    otherwise large-enough cell, run through the zero-force/energy/stress
    calculator (so check_scalars -- epot, volume, com_drift, skew -- never
    has anything to trip on) and given identical, non-zero velocities (so
    their separation, and thus the close_contact trip, stays constant every
    step while still giving save_velocities something real to zero) trips
    close_contact in check_frame on the very first sampled frame, every
    run, deterministically.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dynamics_mod, "get_calculator",
                        lambda *a, **kw: _ZeroForceCalculator())
    a = 11.0
    atoms = Atoms("Cu2", positions=[[5.0, 5.0, 5.0], [5.3, 5.0, 5.0]],
                 cell=[a, a, a], pbc=True)
    v = np.zeros((2, 3))
    v[:, 1] = 0.05                     # identical for both atoms: separation
                                        # (and hence the trip) never changes
    atoms.set_velocities(v)
    cfg = GuardConfig(modes={"com_drift": "off"})  # irrelevant to this probe
    out = md(atoms, "emt", ensemble="NVE", steps=10, warmup_steps=0,
             sample_interval=5, seed=1, guard_config=cfg,
             init_velocities=False, save_velocities=False, name="i2test")
    assert not out.ok and out.guard == "close_contact"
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
              warmup_steps=0, sample_interval=50, seed=1, name="leak1")
    assert out1.ok
    last1 = out1.last_atoms()
    v = np.zeros((len(last1), 3))
    v[:, 0] = 0.5                              # coherent bulk motion, huge
    last1.set_velocities(v)
    out2 = md(last1, "emt", ensemble="NVE", T=300.0, steps=200,
              warmup_steps=0, sample_interval=50, seed=1, init_velocities=False,
              name="leak2")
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


# -- IMPORTANT 4: md() must not silently resize an undersized cell ----------
#
# md() called ensure_min_image(atoms, spec.cutoff) with the default
# auto=True, which is precisely the behaviour an earlier review judged
# Critical and had reverted from relax(). A user passing 32 atoms at 7.20 A
# got relax() refusing with min_image while md() returned ok=True with
# provenance natoms=256, formula=Cu256, a reported a=14.400 A and an energy
# on an 8x basis. relax()'s own docstring argues at length why that is
# wrong (energy is extensive: a silent supercell silently changes every
# extensive quantity in the result); md() is now consistent with it.
def test_md_refuses_undersized_cell_instead_of_silently_supercelling(cu, tmp_path,
                                                                    monkeypatch):
    monkeypatch.chdir(tmp_path)
    small = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))  # 32 atoms, 7.2 A
    assert len(small) == 32
    out = md(small, "emt", ensemble="NVT", T=300.0, steps=10, warmup_steps=0,
             sample_interval=10, seed=1)
    assert not out.ok, "md() must not silently resize an undersized cell"
    assert out.guard == "min_image"
    assert len(out.atoms) == 32, "the returned structure is the one passed in"
    prov = out.provenance.to_dict()
    assert prov["natoms"] == 32 and prov["formula"] == "Cu32"
    # The message has to tell the user how to fix it themselves.
    assert "supercell" in out.message.lower()


def test_md_accepts_an_explicitly_supercelled_cell(cu, tmp_path, monkeypatch):
    """The other half of the contract: resizing is the caller's to do, and
    once they have done it md() runs normally."""
    monkeypatch.chdir(tmp_path)
    from xtal.structure import make_supercell
    small = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    out = md(make_supercell(small, (2, 2, 2)), "emt", ensemble="NVT", T=300.0,
             steps=10, warmup_steps=0, sample_interval=10, seed=1)
    assert out.ok, getattr(out, "message", "")


def test_md_entry_check_honours_caller_min_width_margin(tmp_path, monkeypatch):
    """md()'s undersized-cell entry check (xtal/dynamics.py, just above the
    run-dir creation) used to call ensure_min_image(atoms, spec.cutoff,
    auto=False) without a margin, so it silently used ensure_min_image's own
    default (margin=0.5) instead of the caller's GuardConfig.min_width_margin
    -- disagreeing with GuardEngine.check_frame, which always uses
    2*cutoff + cfg.min_width_margin. relax() (which only ever goes through
    check_frame/check_final, never ensure_min_image) honours the caller's
    margin; md()'s entry check must match it.

    cutoff=5.0 (emt) with min_width_margin=0.0 needs 2*5.0+0.0 = 10.0 A. A
    10.32 A cell (bulk Cu, a=3.44, 3x3x3) clears that but NOT the old
    hardcoded 2*5.0+0.5 = 10.5 A -- so this reproduces relax() accepting a
    structure md() refused, on an identical cell, purely because the
    caller's margin was ignored.
    """
    monkeypatch.chdir(tmp_path)
    atoms = bulk("Cu", "fcc", a=3.44, cubic=True).repeat((3, 3, 3))
    cfg = GuardConfig(min_width_margin=0.0)
    out = md(atoms, "emt", ensemble="NVE", steps=5, warmup_steps=0,
             sample_interval=5, seed=1, guard_config=cfg)
    assert out.ok, getattr(out, "message", "")


# -- CRITICAL 3: provenance must distinguish a guarded run from an ----------
# unguarded one.
def test_provenance_records_effective_guard_configuration(cu, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = relax(cu, "emt")
    armed = md(r, "emt", ensemble="NVT", T=300.0, steps=20, warmup_steps=0,
               sample_interval=20, seed=1, name="armed")
    disarmed_cfg = GuardConfig(modes={g: "off" for g in (
        "volume_drift", "close_contact", "energy", "force", "com_drift",
        "min_image", "skew", "coordination")})
    disarmed = md(r, "emt", ensemble="NVT", T=300.0, steps=20, warmup_steps=0,
                  sample_interval=20, seed=1, guard_config=disarmed_cfg,
                  name="disarmed")
    assert armed.ok and disarmed.ok
    a_prov, d_prov = armed.provenance, disarmed.provenance
    assert a_prov["params"]["guard_config"] != d_prov["params"]["guard_config"], \
        "two runs differing only in guard configuration must not be byte-identical"
    a_modes = a_prov["params"]["guard_config"]["modes"]
    d_modes = d_prov["params"]["guard_config"]["modes"]
    assert a_modes["volume_drift"] == "fail" and a_modes["skew"] == "warn"
    assert all(m == "off" for m in d_modes.values())
    # thresholds, not just modes -- a reader must be able to tell what the
    # armed guards were armed AT.
    assert a_prov["params"]["guard_config"]["thresholds"]["volume_drift"] == 0.25


def test_provenance_records_actual_thresholds_used(cu, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = GuardConfig(volume_drift=0.99, force_max=123.0,
                      coordination_persistence=7)
    out = md(relax(cu, "emt"), "emt", ensemble="NVT", T=300.0, steps=20,
             warmup_steps=0, sample_interval=20, seed=1, guard_config=cfg)
    th = out.provenance["params"]["guard_config"]["thresholds"]
    assert th["volume_drift"] == 0.99
    assert th["force_max"] == 123.0
    assert th["coordination_persistence"] == 7
    json.dumps(out.provenance)   # must stay json.dumps-able


def test_provenance_records_physics_changing_md_parameters(cu, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = relax(cu, "emt")
    a = md(r, "emt", ensemble="NVE", T=300.0, steps=20, warmup_steps=0,
           sample_interval=20, seed=1, name="withvel")
    v = np.zeros((len(r.atoms), 3))
    v[:, 0] = 1e-4
    start = r.atoms.copy()
    start.set_velocities(v)
    b = md(start, "emt", ensemble="NVE", T=300.0, steps=20, warmup_steps=0,
           sample_interval=20, seed=1, init_velocities=False,
           save_velocities=False, max_walltime=600.0, name="novel")
    assert a.ok and b.ok
    for key in ("init_velocities", "save_velocities", "max_walltime"):
        assert key in a.provenance["params"], key
    assert a.provenance["params"]["init_velocities"] is True
    assert b.provenance["params"]["init_velocities"] is False
    assert b.provenance["params"]["save_velocities"] is False
    assert b.provenance["params"]["max_walltime"] == 600.0
    assert a.provenance["params"]["max_walltime"] is None


def test_relax_provenance_records_guard_configuration(cu):
    from xtal.relax import relax as _relax
    a = _relax(cu, "emt", steps=1)
    b = _relax(cu, "emt", steps=1,
               guard_config=GuardConfig(modes={"volume_drift": "off"}))
    pa = a.provenance.to_dict()["params"]
    pb = b.provenance.to_dict()["params"]
    assert pa["guard_config"] != pb["guard_config"]
    assert pa["guard_config"]["modes"]["volume_drift"] == "fail"
    assert pb["guard_config"]["modes"]["volume_drift"] == "off"
    assert pa["guard_interval"] == 10
