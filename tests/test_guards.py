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
    """Fix #1 directly: bulk Cu has no ligands at all, so its coordination
    is always 0 and the guard can never fire on it, regardless of how the
    metal-metal geometry (bond count, second-shell membership, etc.)
    changes. Reproduces the exact setup that used to trip on this fixture
    (deleting near neighbours of atom 0) and asserts it no longer does --
    this is the ~64%-of-steps false positive on bulk fcc Cu at 300 K,
    reduced to its static, deterministic core.
    """
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    eng = make_engine(atoms)
    broken = atoms.copy()
    del broken[[1, 2, 3]]
    trip = eng.check_frame(2, broken)
    assert trip is None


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
    row1 = base_row(cu)
    eng.check_scalars(1, row1)  # seed _last_epot
    row2 = base_row(cu)
    row2["epot_ev"] = row1["epot_ev"] + 10.0  # 10/32 = 0.3125 eV/atom > 0.05
    trip = eng.check_scalars(2, row2)
    assert trip is not None and trip.guard == "energy"


def test_energy_jump_below_threshold_no_trip(cu):
    eng = make_engine(cu)
    eng.set_volume_reference(cu.get_volume())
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
