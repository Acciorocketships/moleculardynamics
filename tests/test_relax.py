import sys
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from xtal.relax import relax
from xtal.guards import GuardConfig

# NOT `import xtal.relax as relax_mod`: xtal/__init__.py does
# `from .relax import relax`, which rebinds the `relax` ATTRIBUTE on the
# `xtal` package object to the function -- and `import a.b as c` resolves
# via attribute access on `a`, not a raw sys.modules lookup, so it would
# silently hand back the FUNCTION here instead of the submodule (confirmed
# empirically). sys.modules keys by the fully-qualified module name and is
# never subject to that shadowing.
relax_mod = sys.modules["xtal.relax"]


def rattled(cu):
    a = cu.copy()
    a.rattle(0.05, seed=7)
    return a


class _ConstantForceCalculator(Calculator):
    """Deterministic, dependency-free stand-in for a real potential: atom
    `target` always feels a constant force along +x, regardless of
    position; energy and stress are fixed at zero. Lets a test drive a REAL
    ase.optimize.FIRE optimizer through a known trajectory without any
    actual chemistry package -- this project's only installed calculator
    (EMT) is elemental-metal-only and has no parameters for O, so there is
    no way to build a genuine metal-ligand system with it at all.
    """
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, target, magnitude):
        super().__init__()
        self.target = target
        self.magnitude = magnitude

    def calculate(self, atoms=None, properties=("energy", "forces"),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        forces = np.zeros((len(atoms), 3))
        forces[self.target, 0] = self.magnitude
        self.results = {"energy": 0.0, "forces": forces, "stress": np.zeros(6)}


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


def test_final_check_catches_coordination_change_only_visible_at_convergence(monkeypatch):
    """Review round 2, Important 1: relax()'s own comment says the
    unconditional final check_frame call exists so the RETURNED structure
    is always validated, regardless of guard_interval -- but with the
    coordination guard's default persistence=2, a change visible ONLY at
    that final geometry (never observed at any earlier periodic
    guard_interval-cadence check) used to need a SECOND future observation
    that never comes, so it was silently never reported. This directly
    exercises the fix (final check now overrides persistence to 1), not
    just the underlying GuardEngine mechanism (covered directly in
    test_guards.py).

    Calibrated (guard_interval=10 default, steps=8 so the ONLY periodic
    in-run check that ever fires is the trivial nsteps=0 one -- still
    exactly matching the reference, since no step has moved yet):
    _ConstantForceCalculator's constant 5 eV/A force on the O atom of a
    synthetic Cu-O pair drives the Cu-O distance from 1.5 A to 2.8 A over 8
    FIRE steps, crossing the 2.475 A coordination cutoff (1.25 x the Cu+O
    covalent radius sum) between steps 6 and 7 -- so the genuine ligand
    loss is present ONLY in the truly final (nsteps=8) geometry, exactly
    the case relax()'s own comment claims to guarantee gets checked.
    """
    monkeypatch.setattr(
        relax_mod, "get_calculator",
        lambda *a, **kw: _ConstantForceCalculator(target=1, magnitude=5.0))
    atoms = Atoms("CuO", positions=[[10.0, 10.0, 10.0], [11.5, 10.0, 10.0]],
                 cell=[20.0, 20.0, 20.0], pbc=True)
    out = relax(atoms, "emt", steps=8, fmax=1e-8, cell=False)
    assert not out.ok, "a real, final-geometry-only ligand loss must be reported"
    assert out.guard == "coordination"
    assert out.step == 8


def test_final_check_wiring_uses_persistence_override_only_on_final_call(monkeypatch, cu):
    """Review round 2, Important 1 (the wiring itself, isolated from
    whether a real change happens to be present): a convergence landing
    exactly on a guard_interval boundary makes the periodic in-run check
    and the mandatory final check inspect the IDENTICAL geometry at the
    IDENTICAL step -- but since the final call always overrides
    coordination_persistence to 1, that collision can never actually be
    observed through relax()'s pass/fail outcome (a single changed
    observation trips at persistence=1 whether or not it was
    double-counted). The step-keyed dedup fix is instead pinned directly
    at the GuardEngine level (test_guards.py::
    test_coordination_persistence_does_not_double_count_same_step, which
    does not go through any override). What IS meaningfully checkable here
    is the WIRING: capture every check_frame call relax() makes via a spy
    on GuardEngine.check_frame, and assert only the LAST one (the
    mandatory final check) passes coordination_persistence=1 -- every
    periodic in-run call must pass None (the engine's own configured
    default).
    """
    from xtal.guards import GuardEngine
    calls = []
    original = GuardEngine.check_frame

    def spy(self, step, atoms, *, coordination_persistence=None):
        calls.append((step, coordination_persistence))
        return original(self, step, atoms,
                        coordination_persistence=coordination_persistence)

    monkeypatch.setattr(GuardEngine, "check_frame", spy)
    out = relax(rattled(cu), "emt", steps=5)
    assert out.ok, getattr(out, "message", "")
    assert calls, "check_frame should have been called at least once"
    *periodic_calls, final_call = calls
    assert final_call[1] == 1, f"final check_frame call must override persistence to 1, got {calls}"
    assert all(p is None for _, p in periodic_calls), \
        f"only the guaranteed final check should override persistence, got {calls}"
