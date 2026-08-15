import numpy as np
import pytest
from ase.build import bulk
from xtal.guards import GuardConfig, GuardEngine, METALS


def make_engine(atoms, **cfg_kwargs):
    cfg = GuardConfig(**cfg_kwargs)
    eng = GuardEngine(cfg, cutoff=1.0, temperature_K=300.0, atoms0=atoms)
    return eng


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


def test_coordination_guard_metal():
    # Cu is a metal; delete a neighbor -> coordination of atom 0 changes
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    assert "Cu" in METALS
    eng = make_engine(atoms)
    broken = atoms.copy()
    del broken[[1, 2, 3]]
    trip = eng.check_frame(2, broken)
    assert trip is not None and trip.guard == "coordination"


def test_mode_off_disables(cu):
    eng = make_engine(cu, modes={"com_drift": "off"})
    row = base_row(cu)
    row["com_speed"] = 1e6
    assert eng.check_scalars(5, row) is None
