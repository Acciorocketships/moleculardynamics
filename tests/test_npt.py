import numpy as np
import ase.io
from ase.build import bulk
from ase.geometry import cellpar_to_cell
from xtal.dynamics import md
from xtal.guards import GuardConfig
from xtal.relax import relax


# (6,6,6), not (3,3,3): the rhombohedral primitive fcc cell at a=3.6 has a
# perpendicular width of only 2.08 A per repeat, so a (3,3,3) repeat is
# 6.24 A -- below the 2*cutoff(5.0) + 0.5 = 10.5 A min-image requirement.
# These two tests used to pass a (3,3,3) repeat, which meant relax() refused
# it with min_image (its RunFailure was fed straight on into md() unnoticed,
# since RunFailure also carries .atoms) and md() then SILENTLY auto-
# supercelled it (2,2,2) up to exactly 216 atoms. md() no longer resizes
# anything (review IMPORTANT 4), so the size is now stated here instead:
# (6,6,6) is 12.47 A and 216 atoms -- bit-for-bit the same system the
# auto-supercell was building all along, at the same runtime, with relax()
# now genuinely running instead of failing.
_RHOMBOHEDRAL_REPS = (6, 6, 6)


def test_npt_runs_on_triclinic_cell(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    primitive = bulk("Cu", "fcc", a=3.6).repeat(_RHOMBOHEDRAL_REPS)  # 216 atoms
    r = relax(primitive, "emt")
    assert r.ok, getattr(r, "message", "")
    # M6: steps=300/warmup_steps=100 (not 800/200) -- measured to still
    # clear every assertion with margin (volume drift ~0.0085 against the
    # 0.10 limit; mean T ~291K inside (150,500)) in ~13s instead of ~32s.
    # Suite runtime is a real cost paid by every later task.
    t = md(r, "emt", ensemble="NPT", T=300.0, P=0.0, steps=300,
           warmup_steps=100, sample_interval=100, seed=9,
           bulk_modulus_guess=140.0)  # Cu is stiff
    assert t.ok, getattr(t, "message", "")
    prod = t.scalars[t.scalars["stage"] == 1]
    v0 = prod["vol_A3"][0]
    assert abs(prod["vol_A3"][-1] / v0 - 1.0) < 0.10   # no collapse/explosion
    mean_T, _ = t.temperature(equilibration=0.5)
    assert 150 < mean_T < 500


def test_npt_frames_stay_in_user_orientation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    primitive = bulk("Cu", "fcc", a=3.6).repeat(_RHOMBOHEDRAL_REPS)
    r = relax(primitive, "emt")
    assert r.ok, getattr(r, "message", "")
    t = md(r, "emt", ensemble="NPT", T=200.0, steps=300, warmup_steps=100,
           sample_interval=100, seed=2, bulk_modulus_guess=140.0)
    assert t.ok
    last = t.last_atoms()
    # user orientation = standard lower-triangular, NOT NPT's upper-triangular
    c = last.cell[:]
    assert abs(c[0, 1]) < 1e-8 and abs(c[0, 2]) < 1e-8 and abs(c[1, 2]) < 1e-8
    # cellpar continuity with input: a stayed a (rhombohedral 60-deg angles)
    assert np.allclose(last.cell.cellpar()[3:], r.atoms.cell.cellpar()[3:], atol=15.0)


def test_npt_cell_actually_fluctuates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # M6: (3,3,3) repeat of the CUBIC conventional cell (108 atoms, 10.8 A)
    # instead of (2,2,2) (32 atoms, 7.2 A). The (2,2,2) cell's 7.2 A width
    # is below ensure_min_image's 2*5.0+0.5=10.5 A requirement, so md()
    # silently auto-supercells it up to 256 atoms every run -- 10.8 A clears
    # 10.5 A outright and skips that expansion entirely, for a meaningfully
    # smaller (and faster) system with no assertion weakened.
    cubic = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
    r = relax(cubic, "emt")
    t = md(r, "emt", ensemble="NPT", T=400.0, steps=600, warmup_steps=100,
           sample_interval=100, seed=4, bulk_modulus_guess=140.0)
    assert t.ok
    prod = t.scalars[t.scalars["stage"] == 1]
    assert prod["a"].std() > 1e-4   # the barostat is alive


def test_npt_preserves_axis_identity_on_low_symmetry_cell(tmp_path, monkeypatch):
    """I2: neither fixture above can ever detect an a/b/c (or angle)
    identity swap. Rhombohedral is 7.6368/7.6368/7.6368 with 60/60/60 and
    cubic is 7.2^3 with 90/90/90 -- both are numerically IDENTICAL to their
    own npt_flip-relabeled cellpar ((a,b,c)->(c,b,a) is invisible when
    a==b==c and alpha==beta==gamma), so test_npt_frames_stay_in_user_
    orientation's "a stayed a" comment was aspirational, not tested: an
    a<->c swap bug in the flip/user_view wiring would pass every existing
    assertion silently. This test uses a genuinely low-symmetry triclinic
    cell -- three distinct lengths, three distinct non-90-degree angles --
    where a swap IS numerically detectable.

    Built by affinely straining a (4,4,4)-repeat cubic Cu cell (256 atoms,
    a=b=c=14.4 A, 90/90/90) to a target cellpar with three distinct lengths
    and angles (14.4/15.1/15.8 A, 87/94/97 deg) via set_cell(...,
    scale_atoms=True), then relax(cell=False) to bring atomic positions to
    local mechanical equilibrium AT that fixed, deliberately-distorted cell
    shape -- a homogeneous (Bravais-lattice-preserving) affine strain
    leaves every atom's local force exactly balanced by symmetry regardless
    of strain magnitude, so this reliably converges in 0 relaxation steps.
    A full variable-cell relax() (the default, cell=True) must NOT be used
    here: it would relax the cell SHAPE back toward Cu's true (cubic)
    equilibrium under zero target pressure, erasing the deliberately
    triclinic starting point this test depends on.
    """
    monkeypatch.chdir(tmp_path)
    base = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((4, 4, 4))  # 256 atoms
    target_cellpar = np.array([14.4, 15.1, 15.8, 87.0, 94.0, 97.0])
    tric = base.copy()
    tric.set_cell(cellpar_to_cell(target_cellpar), scale_atoms=True)
    r = relax(tric, "emt", cell=False)
    input_cellpar = r.atoms.cell.cellpar()
    assert np.allclose(input_cellpar, target_cellpar)  # sanity: cell truly untouched

    # cell_shape off: this fixture is a DELIBERATELY strained triclinic cell
    # (14.4/15.1/15.8 A at 87/94/97 deg) chosen so an axis swap would be
    # numerically visible -- it is not an equilibrium structure, so under NPT
    # it legitimately relaxes (c contracts 5.0%) and the guard correctly fires.
    # The guard assumes a run starts near equilibrium; this test deliberately
    # does not. Axis identity is what is under test here, not cell stability.
    t = md(r, "emt", ensemble="NPT", T=300.0, steps=300, warmup_steps=100,
           sample_interval=100, seed=3, bulk_modulus_guess=140.0,
           guard_config=GuardConfig(modes={"cell_shape": "off"}))
    assert t.ok, getattr(t, "message", "")
    prod = t.scalars[t.scalars["stage"] == 1]
    first = prod[0]
    logged = np.array([first["a"], first["b"], first["c"],
                       first["alpha"], first["beta"], first["gamma"]])
    # identity, not physics: the first logged production row (one MD step
    # past warmup, at fixed cell shape) must land close to the INPUT
    # cellpar, IN ORDER -- an a/b/c identity swap would show up here as
    # e.g. logged "a" landing near input c (15.8) instead of input a (14.4).
    assert np.allclose(logged, input_cellpar, atol=1.0)
    # ordering a < b < c must survive, not come out permuted -- checked at
    # this same first-production row, not across the whole run: the
    # imposed 87/94/97-degree strain is far from Cu's true (cubic)
    # equilibrium, so the barostat drives a real, large-amplitude elastic
    # "ringing" as the cell responds over the rest of production (measured:
    # a and b genuinely cross partway through this test's own 300 steps --
    # confirmed physical, not a bug, by cross-checking against
    # test_npt_cell_actually_fluctuates's similar-amplitude oscillation) --
    # a confound for an ordering check, not something an axis-identity
    # check should be sensitive to.
    assert first["a"] < first["b"] < first["c"]


def test_npt_runfailure_atoms_reflects_offending_frame(tmp_path, monkeypatch):
    """I1: RunFailure.atoms must reflect the CURRENT (offending) state at
    the moment a guard trips, not the pre-production reference state.

    Before this fix, the guard-trip return path handed back bare `atoms`.
    That is correct for NVE/NVT (there, logger.atoms IS atoms -- the same
    live object the whole run). It is wrong for NPT: once _make_npt
    returns, `atoms` never propagates again (only the flipped copy,
    logger.atoms, does) -- so a volume_drift trip would report a returned
    structure whose volume is EXACTLY the reference it supposedly drifted
    away from, rather than the structure that actually tripped the guard.
    Forced deterministically with a tight volume_drift tolerance (0.001)
    and a hot NPT run (T=800K) so the trip fires quickly (~step 28) and
    reproducibly.
    """
    monkeypatch.chdir(tmp_path)
    cubic = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
    r = relax(cubic, "emt")
    tight = GuardConfig(volume_drift=0.001)
    out = md(r, "emt", ensemble="NPT", T=800.0, steps=200, warmup_steps=0,
             sample_interval=20, seed=1, bulk_modulus_guess=140.0,
             guard_config=tight, name="i1_npt_test")
    assert not out.ok and out.guard == "volume_drift"
    with ase.io.Trajectory(out.run_dir.frames_traj) as traj:
        offending = traj[-1]
    # matches the offending (last-written) frame's volume exactly...
    assert abs(out.atoms.get_volume() - offending.get_volume()) < 1e-9
    # ...and is NOT the pre-production reference volume it drifted away
    # from (the bug this test targets: before the fix these were equal).
    assert abs(out.atoms.get_volume() / r.atoms.get_volume() - 1.0) > 1e-4


def test_npt_com_drift_guard_is_inert(tmp_path, monkeypatch):
    """I3: pins a real, surprising ASE behavior rather than leaving it as
    undocumented folklore in a comment. The same huge coherent bulk
    velocity that reliably trips com_drift under NVE
    (test_com_guard_trips_on_bulk_drift in test_dynamics.py) does NOT trip
    it under NPT: ase.md.melchionna.MelchionnaNPT.__init__ calls its own
    zero_center_of_mass_momentum() unconditionally at integrator
    construction time, before the first production step ever runs --
    independent of FixCom or init_velocities. xtal does not (and per the
    task brief, should not) work around ASE's own COM handling for this
    specific integrator; this test documents that com_drift is currently
    inert under NPT rather than leaving that assumption unverified.
    """
    monkeypatch.chdir(tmp_path)
    cubic = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
    r = relax(cubic, "emt")
    drifting = r.atoms.copy()
    v = np.zeros((len(drifting), 3))
    v[:, 0] = 0.5                              # coherent bulk motion, huge
    drifting.set_velocities(v)
    out = md(drifting, "emt", ensemble="NPT", T=300.0, steps=100,
             warmup_steps=0, sample_interval=50, seed=1, init_velocities=False,
             bulk_modulus_guess=140.0)
    assert out.ok   # NOT com_drift -- ASE zeroed the drift before this guard could see it
