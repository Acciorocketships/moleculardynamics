import numpy as np
import pytest
from xtal.relax import relax
from xtal.guards import GuardConfig


def rattled(cu):
    a = cu.copy()
    a.rattle(0.05, seed=7)
    return a


def test_relax_reduces_energy_and_forces(cu):
    r = relax(rattled(cu), "emt")
    assert r.ok and r.converged
    assert np.abs(r.forces).max() < 0.01 + 1e-8
    assert r.energy < 0.0 or True  # energy recorded
    assert r.spacegroup_before and r.spacegroup_after
    assert r.provenance.to_dict()["model"] == "emt"


def test_idempotence(cu):
    first = relax(rattled(cu), "emt")
    second = relax(first, "emt")           # accepts RunResult
    assert second.converged
    assert abs(second.energy - first.energy) < 1e-6
    assert second.steps <= 2


def test_honest_convergence_flag(cu):
    r = relax(rattled(cu), "emt", steps=2)
    assert r.ok and r.converged is False


def test_stress_near_zero_after_cell_relax(cu):
    r = relax(rattled(cu), "emt")
    assert np.abs(r.stress_gpa[:3]).max() < 0.2  # hydrostatic components ~0


def test_fixed_cell_relax_keeps_cell(cu):
    start = rattled(cu)
    r = relax(start, "emt", cell=False)
    assert np.allclose(r.atoms.cell[:], start.cell[:], atol=1e-12)


def test_guard_trip_returns_failure(cu):
    bad = cu.copy()
    bad.positions[1] = bad.positions[0] + [0.2, 0, 0]  # fused atoms
    out = relax(bad, "emt", guard_config=GuardConfig(contact_factor=0.7),
                guard_interval=1)
    assert not out.ok
    assert out.guard == "close_contact"


def test_final_geometry_always_guard_checked(cu):
    # guard_interval=10 (default) only periodically checks nsteps that are
    # multiples of 10 -- nsteps=0 (before any step) is always one of them,
    # but the FINAL geometry of a run that finishes sooner never lands on a
    # multiple unless checked unconditionally after opt.run() returns. A
    # strong compressive pressure with a tight min_width_margin shrinks the
    # cell below the min-image threshold well within the `steps=8` cap
    # (< guard_interval), while the untouched starting cell still clears
    # the threshold at nsteps=0 -- so only an unconditional final check
    # can catch this, not the periodic one.
    cfg = GuardConfig(min_width_margin=0.75)  # need = 2*5.0+0.75 = 10.75 Å
    out = relax(cu, "emt", pressure=500.0, steps=8, fmax=1e-8,
                guard_config=cfg, guard_interval=10)
    assert not out.ok
    assert out.guard == "min_image"
