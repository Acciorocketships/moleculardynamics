import numpy as np
from ase.build import bulk
from xtal.dynamics import md
from xtal.guards import GuardConfig
from xtal.relax import relax
from xtal.structure import npt_flip, is_upper_triangular

# Same pre-existing, already-diagnosed calibration issue documented at the
# top of test_dynamics.py (_BULK_CU_GUARD there): the default coordination
# guard counts METAL-METAL contacts, so on bulk Cu ordinary thermal
# vibration nudges a second-shell neighbour past its 1.25x-covalent-radius
# cutoff and trips it. This is unrelated to NPT -- reproduced here with
# guard on: seed=9 trips at step 200 (the LAST step of Langevin NVT
# *warmup*, stage 0, before NPT production is ever reached: atom 35,
# coordination 12->13) and seed=4 trips at step 100 (same story, atom 34).
# NPT can only make this worse (the cell -- and so interatomic distances --
# fluctuates more under a barostat than under fixed-cell warmup), so this
# override is applied uniformly to isolate what these tests actually probe:
# flexible-cell NPT correctness, not this guard's known blindness to bulk
# metallic bonding.
_BULK_CU_GUARD = GuardConfig(modes={"coordination": "off"})


def test_npt_runs_on_triclinic_cell(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    primitive = bulk("Cu", "fcc", a=3.6).repeat((3, 3, 3))  # rhombohedral, 27 atoms
    r = relax(primitive, "emt")
    t = md(r, "emt", ensemble="NPT", T=300.0, P=0.0, steps=800,
           warmup_steps=200, sample_interval=100, seed=9,
           bulk_modulus_guess=140.0,  # Cu is stiff
           guard_config=_BULK_CU_GUARD)
    assert t.ok, getattr(t, "message", "")
    prod = t.scalars[t.scalars["stage"] == 1]
    v0 = prod["vol_A3"][0]
    assert abs(prod["vol_A3"][-1] / v0 - 1.0) < 0.10   # no collapse/explosion
    mean_T, _ = t.temperature(equilibration=0.5)
    assert 150 < mean_T < 500


def test_npt_frames_stay_in_user_orientation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    primitive = bulk("Cu", "fcc", a=3.6).repeat((3, 3, 3))
    r = relax(primitive, "emt")
    t = md(r, "emt", ensemble="NPT", T=200.0, steps=300, warmup_steps=100,
           sample_interval=100, seed=2, bulk_modulus_guess=140.0,
           guard_config=_BULK_CU_GUARD)
    assert t.ok
    last = t.last_atoms()
    # user orientation = standard lower-triangular, NOT NPT's upper-triangular
    c = last.cell[:]
    assert abs(c[0, 1]) < 1e-8 and abs(c[0, 2]) < 1e-8 and abs(c[1, 2]) < 1e-8
    # cellpar continuity with input: a stayed a (rhombohedral 60-deg angles)
    assert np.allclose(last.cell.cellpar()[3:], r.atoms.cell.cellpar()[3:], atol=15.0)


def test_npt_cell_actually_fluctuates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cubic = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    r = relax(cubic, "emt")
    t = md(r, "emt", ensemble="NPT", T=400.0, steps=600, warmup_steps=100,
           sample_interval=100, seed=4, bulk_modulus_guess=140.0,
           guard_config=_BULK_CU_GUARD)
    assert t.ok
    prod = t.scalars[t.scalars["stage"] == 1]
    assert prod["a"].std() > 1e-4   # the barostat is alive
