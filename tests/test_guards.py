import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.spacegroup import crystal
from xtal.guards import GuardConfig, GuardEngine, METALS


def make_engine(atoms, **cfg_kwargs):
    cfg = GuardConfig(**cfg_kwargs)
    eng = GuardEngine(cfg, cutoff=1.0, temperature_K=300.0, atoms0=atoms)
    return eng


def _cuprite():
    """Cu2O (cuprite), space group 224, a=4.2696 Å -- a real metal-heteroatom
    coordination compound, not an elemental metal. Each Cu is linearly bonded
    to 2 O ligands at 1.849 Å (2.475 Å = 1.25x Cu-O covalent-radius-sum
    cutoff, ~0.63 Å headroom), while its nearest Cu-Cu contact sits at
    3.019 Å -- only 0.28 Å inside the 3.30 Å Cu-Cu cutoff. That near-
    degenerate Cu-Cu geometry is exactly what made the old (metal-metal-
    counting) guard report Cu coordination 14 instead of 2 here.
    """
    a = 4.2696
    return crystal(["Cu", "O"], basis=[(0.25, 0.25, 0.25), (0, 0, 0)],
                   spacegroup=224, cellpar=[a, a, a, 90, 90, 90])


def _cuprite_with_ligand_displaced():
    """Same structure with the cell padded 6x (25.6 Å, pure vacuum -- atom
    positions untouched by the padding since scale_atoms=False) and one O
    ligand translated far away in real space. By the 4-Cu:2-O symmetry of
    cuprite, every Cu bonded to that particular O (all 4, by symmetry)
    genuinely loses one ligand: coordination 2 -> 1. The padding exists
    solely so the displaced atom lands in vacuum instead of wrapping back
    near another atom under the minimum-image convention.
    """
    atoms = _cuprite()
    atoms.set_cell(atoms.cell[:] * 6, scale_atoms=False)
    o_idx = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "O"]
    atoms.positions[o_idx[0]] += [20.0, 20.0, 20.0]
    return atoms


def base_row(atoms):
    a, b, c, al, be, ga = atoms.cell.cellpar()
    return {"epot_ev": -1.0 * len(atoms), "vol_A3": atoms.get_volume(),
            "com_speed": 0.0, "alpha": al, "beta": be, "gamma": ga}


def test_volume_guard_trips(cu):
    eng = make_engine(cu)
    eng.set_volume_reference(cu.get_volume())
    row = base_row(cu)
    row["vol_A3"] = cu.get_volume() * 1.5
    trip = eng.check_scalars(10, row)
    assert trip is not None and trip.guard == "volume_drift"


def test_volume_guard_inactive_before_reference(cu):
    eng = make_engine(cu)
    row = base_row(cu)
    row["vol_A3"] = cu.get_volume() * 3
    assert eng.check_scalars(1, row) is None  # warmup: no reference yet


def test_energy_nan_trips(cu):
    eng = make_engine(cu)
    row = base_row(cu)
    row["epot_ev"] = float("nan")
    assert eng.check_scalars(3, row).guard == "energy"


def test_com_guard_trips(cu):
    eng = make_engine(cu)
    row = base_row(cu)
    row["com_speed"] = 1e6  # absurd
    assert eng.check_scalars(5, row).guard == "com_drift"


def test_skew_warns_not_fails(cu):
    eng = make_engine(cu)
    row = base_row(cu)
    row["alpha"] = 20.0
    assert eng.check_scalars(7, row) is None  # skew defaults to warn
    assert any("skew" in w for w in eng.warnings)


def test_close_contact_trips(cu):
    squeezed = cu.copy()
    squeezed.positions[1] = squeezed.positions[0] + [0.3, 0, 0]
    eng = make_engine(cu)
    assert eng.check_frame(1, squeezed).guard == "close_contact"


def test_min_width_trips(cu):
    eng = GuardEngine(GuardConfig(), cutoff=10.0, temperature_K=300.0, atoms0=cu)
    assert eng.check_frame(1, cu).guard == "min_image"  # 7.2 Å < 2*10+0.5


def test_coordination_counts_ligands_not_metal_metal_contacts():
    """The core defect and fix, pinned to real numbers measured on cuprite
    (Cu2O): the old implementation counted Cu-Cu contacts (3.019 Å, inside
    the 3.30 Å Cu-Cu cutoff) alongside genuine Cu-O bonds (1.849 Å, inside
    the 2.475 Å Cu-O cutoff), reporting coordination 14 instead of 2 for
    every Cu atom. Counting only metal<->non-metal neighbours must give 2.
    """
    atoms = _cuprite()
    assert "Cu" in METALS
    eng = make_engine(atoms)
    coord = eng._coordination(atoms)
    cu_idx = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "Cu"]
    assert set(coord) == set(cu_idx)
    assert all(n == 2 for n in coord.values())


def test_coordination_ignores_pure_metal_metal_metal_changes():
    """Fix #1, exercised through check_frame (not just _coordination()
    directly, which test_coordination_counts_ligands_not_metal_metal_
    contacts above already pins) and made to GENUINELY discriminate a
    fix-#1 regression: coordination_persistence=1 means a single
    check_frame call is enough to trip if the ligand filter regresses back
    to counting metal-metal contacts. This matters -- a mutation test
    (revert _coordination to metal-metal counting, keep the default
    persistence=2) showed a version of this test at the default
    persistence still PASSED, because a single check_frame call can never
    satisfy persistence=2 regardless of whether _coordination is correct;
    it was accidentally being saved by the persistence gate, not by fix #1
    (review round 2, Important 3).

    Correctness note (review round 2, Important 4): this does NOT claim
    "the guard can never fire on a pure-metal system, period" -- that
    would be false (see test_coordination_missing_atom_is_detected below:
    a metal atom that disappears entirely still trips, via the same
    `current is None` path any other missing atom would). It claims only
    that ligand coordination is blind to metal-metal GEOMETRY among atoms
    that continue to exist -- bulk Cu has no non-metal neighbours to lose,
    gain, or miscount, so its ligand count stays 0 no matter how its
    metal-metal neighbour shells rearrange. Reproduced by MOVING (not
    deleting) a near-neighbour of atom 0 far away in a padded cell -- every
    original atom index still exists, so there is no missing-atom signal
    to confound this with; confirmed the old (metal-metal-counting)
    _coordination reports atom 0's raw neighbour count changing 12 -> 2
    for this exact move, so this move is a genuine discriminator, not a
    no-op.
    """
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    moved = atoms.copy()
    moved.set_cell(atoms.cell[:] * 4, scale_atoms=False)  # vacuum padding
    moved.positions[1] += [15.0, 15.0, 15.0]              # far from atom 0
    eng = make_engine(atoms, coordination_persistence=1)
    trip = eng.check_frame(2, moved)
    assert trip is None


def test_coordination_missing_atom_is_detected():
    """Restores the coverage test_coordination_ignores_pure_metal_metal_
    metal_changes used to (mis)claim, correctly attributed this time
    (review round 2, Important 4): a metal atom that disappears entirely
    (deleted from the structure) is a distinct, always-detected event via
    check_frame's `current is None` branch -- the same persistence-gated
    path used for any other coordination change. This is NOT contradicted
    by fix #1's ligand-only filtering, which only concerns SURVIVING
    atoms' metal-metal neighbours (see the test above).
    coordination_persistence=1 isolates detection from timing, matching
    test_coordination_guard_detects_real_ligand_loss's pattern.
    """
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    eng = make_engine(atoms, coordination_persistence=1)
    broken = atoms.copy()
    del broken[[1, 2, 3]]
    trip = eng.check_frame(2, broken)
    assert trip is not None and trip.guard == "coordination"
    assert "missing" in trip.message


def test_coordination_guard_detects_real_ligand_loss():
    """The critical test: the fix must not have simply disarmed the guard.
    A genuine metal-ligand coordination change (one O ligand displaced far
    from every Cu it was bonded to, 2 -> 1) must still trip. persistence=1
    isolates "is a real change detected at all" from the separate
    persistence-timing tests below.
    """
    ref = _cuprite()
    eng = make_engine(ref, coordination_persistence=1)
    changed = _cuprite_with_ligand_displaced()
    trip = eng.check_frame(1, changed)
    assert trip is not None and trip.guard == "coordination"


def test_coordination_flicker_does_not_trip():
    """A coordination change that reverts before persistence is reached (a
    single flickering frame, e.g. thermal noise nudging a borderline
    contact in and back out) must never trip -- physically this models a
    thermal wobble, not a real dissociation.
    """
    ref = _cuprite()
    eng = make_engine(ref)  # default coordination_persistence == 2
    changed = _cuprite_with_ligand_displaced()
    assert eng.check_frame(1, changed) is None    # streak 1 < 2
    assert eng.check_frame(2, ref) is None         # reverts: streak resets to 0
    assert eng.check_frame(3, changed) is None     # streak restarts at 1 < 2


def test_coordination_persisting_change_trips():
    """The same change, sustained for coordination_persistence consecutive
    check_frame calls, must trip -- the "real dissociation" case the
    flicker test above is contrasted against.
    """
    ref = _cuprite()
    eng = make_engine(ref)  # default coordination_persistence == 2
    changed = _cuprite_with_ligand_displaced()
    assert eng.check_frame(1, changed) is None     # streak 1 < 2
    trip = eng.check_frame(2, changed)              # streak 2 >= 2
    assert trip is not None and trip.guard == "coordination"


def test_coordination_persistence_default_is_two():
    assert GuardConfig().coordination_persistence == 2


def test_coordination_persistence_is_configurable():
    ref = _cuprite()
    eng = make_engine(ref, coordination_persistence=3)
    changed = _cuprite_with_ligand_displaced()
    assert eng.check_frame(1, changed) is None
    assert eng.check_frame(2, changed) is None      # still short of 3
    trip = eng.check_frame(3, changed)
    assert trip is not None and trip.guard == "coordination"


def test_coordination_persistence_rejects_non_positive():
    """Review round 2, MINOR 7: <= 0 used to silently behave like 1 (any
    non-positive threshold is trivially satisfied the instant an atom is
    ever observed as changed) instead of erroring -- a confusing,
    undocumented footgun rather than a crash. GuardConfig must now reject
    it loudly at construction time.
    """
    with pytest.raises(ValueError, match=r"coordination_persistence"):
        GuardConfig(coordination_persistence=0)
    with pytest.raises(ValueError, match=r"coordination_persistence"):
        GuardConfig(coordination_persistence=-1)


def test_coordination_persistence_field_after_modes():
    """Review round 2, MINOR 6 regression guard: coordination_persistence
    must stay declared AFTER `modes` in GuardConfig's field order --
    GuardConfig is a public export, and a positional caller written
    against the pre-existing field order would otherwise have their
    `modes` argument silently rebound to coordination_persistence instead.
    """
    import dataclasses
    names = [f.name for f in dataclasses.fields(GuardConfig)]
    assert names.index("modes") < names.index("coordination_persistence")


def test_coordination_persistence_override_reports_immediately():
    """The override relax() and md() each pass on their own mandatory,
    unconditional final check (review round 2, Important 1 / Important 2):
    coordination_persistence=1 passed directly to check_frame trips on a
    SINGLE observation of a genuine change, regardless of the engine's own
    configured persistence (here, the default 2) -- this is what lets a
    change visible only in a truly final geometry (never observed at any
    earlier periodic/cadence check) still get reported, rather than
    silently needing a second observation that will never come.
    """
    ref = _cuprite()
    eng = make_engine(ref)  # default coordination_persistence == 2
    changed = _cuprite_with_ligand_displaced()
    trip = eng.check_frame(1, changed, coordination_persistence=1)
    assert trip is not None and trip.guard == "coordination"


def test_coordination_persistence_does_not_double_count_same_step():
    """Review round 2, Important 1: relax()'s and md()'s mandatory final
    check_frame call can coincide -- same step, same unchanged Atoms --
    with the LAST periodic in-run/sampled check whenever convergence (or
    the last production step) lands exactly on a guard_interval/
    sample_interval boundary. Before this fix, that coincidence silently
    inflated the persistence streak: two check_frame(20, moved) calls on
    one never-advanced Atoms went None -> GuardTrip under the default
    persistence=2, purely from being asked about the IDENTICAL frame
    twice, not from two genuinely distinct observations. Reproduced
    directly at the engine level, independent of relax()/md()'s own
    final-check wiring (covered separately in test_relax.py/
    test_dynamics.py).
    """
    ref = _cuprite()
    eng = make_engine(ref)  # default coordination_persistence == 2
    changed = _cuprite_with_ligand_displaced()
    assert eng.check_frame(20, changed) is None    # streak 1 < 2
    assert eng.check_frame(20, changed) is None    # SAME step: must not double-count
    # a genuinely distinct THIRD observation (a different step) still
    # accumulates normally and completes persistence:
    trip = eng.check_frame(21, changed)
    assert trip is not None and trip.guard == "coordination"


def test_mode_off_disables(cu):
    eng = make_engine(cu, modes={"com_drift": "off"})
    row = base_row(cu)
    row["com_speed"] = 1e6
    assert eng.check_scalars(5, row) is None


def test_warn_mode_does_not_mask_later_fail_guard(cu):
    """A guard set to warn must not suppress evaluation of later guards.

    check_scalars checks energy -> volume_drift -> com_drift -> skew in
    order. Reproduces a real scenario: the energy-jump guard is merely
    warned, but a 50% volume explosion (still in default fail mode) must
    still be reported. Before the fix, `return self._emit(...)` returned
    unconditionally, so the warned energy branch swallowed the volume trip.
    """
    cfg = GuardConfig(modes={"energy": "warn"})
    eng = GuardEngine(cfg, cutoff=1.0, temperature_K=300.0, atoms0=cu)
    eng.set_volume_reference(cu.get_volume())
    eng.arm_energy_jump()   # the jump half is opt-in (md production only)
    eng.check_scalars(1, base_row(cu))  # seeds _last_epot

    row2 = base_row(cu)
    row2["epot_ev"] += 10.0             # ~0.31 eV/atom jump: only WARNED
    row2["vol_A3"] = cu.get_volume() * 1.5  # 50% volume explosion: still FAIL

    trip = eng.check_scalars(2, row2)
    assert trip is not None and trip.guard == "volume_drift"
    assert any("energy" in w for w in eng.warnings)


def test_energy_jump_trips(cu):
    eng = make_engine(cu)
    eng.set_volume_reference(cu.get_volume())
    eng.arm_energy_jump()
    row1 = base_row(cu)
    eng.check_scalars(1, row1)  # seed _last_epot
    row2 = base_row(cu)
    row2["epot_ev"] = row1["epot_ev"] + 10.0  # 10/32 = 0.3125 eV/atom > 0.05
    trip = eng.check_scalars(2, row2)
    assert trip is not None and trip.guard == "energy"


def test_energy_jump_is_off_until_armed(cu):
    """The jump half of the "energy" guard is opt-in: md() arms it at the
    start of production (spec section 9 scopes it there), relax() never
    does (an optimizer's energy changes by design -- see
    tests/test_relax.py::test_relax_does_not_false_trip_energy_jump_on_a_
    normal_relaxation for the measured false-trip rates). A volume
    reference alone must NOT arm it: that coupling was accidental and it
    is what made wiring check_scalars into relax() impossible without
    also importing a guard that fires on correct relaxations."""
    eng = make_engine(cu)
    eng.set_volume_reference(cu.get_volume())      # deliberately no arm call
    row1 = base_row(cu)
    eng.check_scalars(1, row1)
    row2 = base_row(cu)
    row2["epot_ev"] = row1["epot_ev"] + 10.0       # 0.3125 eV/atom
    assert eng.check_scalars(2, row2) is None
    eng.arm_energy_jump()
    row3 = base_row(cu)
    row3["epot_ev"] = row2["epot_ev"] + 10.0
    trip = eng.check_scalars(3, row3)
    assert trip is not None and trip.guard == "energy"


def test_nan_energy_trips_even_when_jump_guard_is_unarmed(cu):
    """The NaN/inf half of the energy guard is always on -- it is a genuine
    numerical-failure detector with no false-positive mode, so relax()
    (which never arms the jump half) still gets it."""
    eng = make_engine(cu)
    row = base_row(cu)
    row["epot_ev"] = float("nan")
    trip = eng.check_scalars(1, row)
    assert trip is not None and trip.guard == "energy"


def test_energy_jump_below_threshold_no_trip(cu):
    eng = make_engine(cu)
    eng.set_volume_reference(cu.get_volume())
    eng.arm_energy_jump()
    row1 = base_row(cu)
    eng.check_scalars(1, row1)  # seed _last_epot
    row2 = base_row(cu)
    row2["epot_ev"] = row1["epot_ev"] + 0.1  # 0.1/32 ~ 0.003 eV/atom < 0.05
    trip = eng.check_scalars(2, row2)
    assert trip is None


def test_force_guard_trips(cu):
    atoms = cu.copy()
    forces = np.zeros((len(atoms), 3))
    forces[0, 0] = 100.0  # > force_max default 50 eV/A
    atoms.calc = SinglePointCalculator(atoms, forces=forces, energy=0.0)
    eng = make_engine(cu)
    trip = eng.check_frame(1, atoms)
    assert trip is not None and trip.guard == "force"


def test_force_guard_below_threshold_no_trip(cu):
    atoms = cu.copy()
    forces = np.zeros((len(atoms), 3))
    forces[0, 0] = 1.0  # well below force_max default 50 eV/A
    atoms.calc = SinglePointCalculator(atoms, forces=forces, energy=0.0)
    eng = make_engine(cu)
    trip = eng.check_frame(1, atoms)
    assert trip is None


# -- cell_shape: found by running three universal MLIPs on Cu(acac)2 at 190 K.
# All three completed with EVERY existing guard silent while producing cells
# 7-11.5% wrong on b, because the distortion was at roughly constant volume:
# volume_drift watches V/V0 and skew watches angles, and a cell where one axis
# grows while another shrinks passes both.
def test_cell_shape_catches_constant_volume_distortion(cu):
    """The exact failure: one axis grows, another shrinks, V/V0 stays ~1."""
    cfg = GuardConfig()
    eng = GuardEngine(cfg, cutoff=1.0, temperature_K=300.0, atoms0=cu)
    a, b, c, al, be, ga = cu.cell.cellpar()
    eng.set_volume_reference(cu.get_volume())
    eng.set_cell_reference((a, b, c))
    row = {"epot_ev": -1.0 * len(cu), "vol_A3": cu.get_volume(),
           "com_speed": 0.0, "alpha": al, "beta": be, "gamma": ga,
           "a": a, "b": b, "c": c}
    assert eng.check_scalars(1, row) is None            # unchanged: silent
    # b +10%, a -9.1% -> volume essentially unchanged, so volume_drift cannot see it
    row2 = dict(row, a=a * 0.909, b=b * 1.10)
    row2["vol_A3"] = cu.get_volume() * 0.909 * 1.10
    assert abs(row2["vol_A3"] / cu.get_volume() - 1.0) < cfg.volume_drift
    trip = eng.check_scalars(2, row2)
    assert trip is not None and trip.guard == "cell_shape"
    assert "b changed by" in trip.message


def test_cell_shape_tolerates_ordinary_thermal_fluctuation(cu):
    """MgO at 297 K fluctuated 0.14% per axis; urea+D3 moved 1.8%. Neither is
    a distortion and neither may trip."""
    cfg = GuardConfig()
    eng = GuardEngine(cfg, cutoff=1.0, temperature_K=300.0, atoms0=cu)
    a, b, c, al, be, ga = cu.cell.cellpar()
    eng.set_cell_reference((a, b, c))
    for scale in (1.0014, 0.9986, 1.018, 0.982):        # 0.14% and 1.8%
        row = {"epot_ev": -1.0 * len(cu), "vol_A3": cu.get_volume(),
               "com_speed": 0.0, "alpha": al, "beta": be, "gamma": ga,
               "a": a * scale, "b": b, "c": c}
        assert eng.check_scalars(3, row) is None


def test_cell_shape_is_unarmed_until_a_reference_is_set(cu):
    """relax() never arms it -- a relaxation is supposed to change cell shape."""
    eng = GuardEngine(GuardConfig(), cutoff=1.0, temperature_K=300.0, atoms0=cu)
    a, b, c, al, be, ga = cu.cell.cellpar()
    row = {"epot_ev": -1.0 * len(cu), "vol_A3": cu.get_volume(),
           "com_speed": 0.0, "alpha": al, "beta": be, "gamma": ga,
           "a": a * 2.0, "b": b, "c": c}          # 100% change
    assert eng.check_scalars(1, row) is None


def test_unknown_guard_mode_is_rejected_not_silently_treated_as_fail(cu):
    """A typo like "of" instead of "off" used to fall through to fail mode --
    safe, but the exact opposite of what the caller asked for, with no signal."""
    with pytest.raises(ValueError, match="unknown guard mode"):
        GuardEngine(GuardConfig(modes={"com_drift": "of"}),
                    cutoff=1.0, temperature_K=300.0, atoms0=cu)


def test_valid_guard_modes_are_accepted(cu):
    for mode in ("fail", "warn", "off"):
        GuardEngine(GuardConfig(modes={"com_drift": mode}),
                    cutoff=1.0, temperature_K=300.0, atoms0=cu)


# -- coordination_tolerance: found by running mattersim+D3 on Cu(acac)2. The
# multiplicative 1.25x criterion gives Cu-C a 0.650 A window against Cu-O's
# 0.525 A, even though a real Cu-C bond is no longer than Cu-O. Chelate ring
# carbons sit 2.75-2.85 A out and crossed it on thermal motion, tripping
# `coordination 4 -> 5` on a ring carbon at 2.576 A while all four donor
# oxygens were unchanged. Chelates are most of coordination chemistry.
def _cu_o4_plus_ring_carbon(c_distance):
    """Square-planar CuO4 with one carbon at a chosen distance."""
    from ase import Atoms
    pos = [(0, 0, 0), (1.95, 0, 0), (-1.95, 0, 0), (0, 1.95, 0), (0, -1.95, 0),
           (0, 0, c_distance)]
    return Atoms("CuOOOO C".replace(" ", ""), positions=pos,
                 cell=[24, 24, 24], pbc=True)


def test_coordination_ignores_a_chelate_ring_carbon_at_realistic_distance(cu):
    """A ring carbon at 2.576 A -- the exact observed distance -- must not
    count. Under the old 1.25x criterion (Cu-C cutoff 2.600 A) it did."""
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list
    cfg = GuardConfig()
    at = _cu_o4_plus_ring_carbon(2.576)
    cut = covalent_radii[at.numbers] + 0.5 * cfg.coordination_tolerance
    ii, jj = neighbor_list("ij", at, cut)
    sym = at.get_chemical_symbols()
    assert sum(1 for k in range(len(ii))
               if ii[k] == 0 and sym[jj[k]] not in METALS) == 4


def test_coordination_still_catches_a_genuine_ligand_loss(cu):
    """The fix must not disarm the guard: pull a donor oxygen away and the
    count must drop."""
    at = _cu_o4_plus_ring_carbon(2.576)
    eng = GuardEngine(GuardConfig(coordination_persistence=1),
                      cutoff=1.0, temperature_K=190.0, atoms0=at)
    assert eng.check_frame(1, at) is None
    moved = at.copy()
    moved.positions[1] = (7.0, 0, 0)          # one donor O leaves
    trip = eng.check_frame(2, moved)
    assert trip is not None and trip.guard == "coordination"
    assert "4 -> 3" in trip.message
