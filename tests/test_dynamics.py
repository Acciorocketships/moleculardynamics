import numpy as np
import pytest
from ase import Atoms
from xtal.dynamics import md
from xtal.guards import GuardConfig
from xtal.relax import relax


def short_md(atoms, **kw):
    defaults = dict(ensemble="NVT", T=300.0, steps=300, warmup_steps=100,
                    sample_interval=50, seed=11)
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
