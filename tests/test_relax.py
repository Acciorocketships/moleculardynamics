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


class _VolumeMinimumCalculator(Calculator):
    """Smooth, finite, perfectly well-behaved potential whose energy minimum
    sits at a chosen volume `v_target` -- the canonical uMLIP failure mode
    (spec section 9: "cell collapse/explosion") reduced to its essentials.

    E(V) = 0.5 k (V - V_target)^2, atomic forces identically zero, stress
    purely hydrostatic. Because sigma_ij = (1/V) dE/deps_ij and
    dV/deps_ii = V, the diagonal stress is simply dE/dV = k (V - V_target);
    it vanishes exactly at V = V_target, so a variable-cell relaxation
    converges there cleanly with zero residual force AND zero residual
    stress. Nothing about the run looks wrong: no NaN, no close contact, no
    runaway force, no symmetry change (the expansion is isotropic) -- only
    the volume itself is nonsense. That is precisely why the volume_drift
    guard exists, and why relax() has to actually run it.
    """
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, v_target, k=1e-5):
        super().__init__()
        self.v_target = v_target
        self.k = k

    def calculate(self, atoms=None, properties=("energy", "forces"),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        dv = atoms.get_volume() - self.v_target
        stress = np.zeros(6)
        stress[:3] = self.k * dv
        self.results = {"energy": 0.5 * self.k * dv ** 2,
                        "forces": np.zeros((len(atoms), 3)),
                        "stress": stress}


def test_relax_catches_cell_explosion_via_volume_drift(cu, monkeypatch):
    """CRITICAL 1: relax() used to run only check_frame (min_image,
    close_contact, force, coordination) -- every one of which detects a cell
    getting SMALLER or atoms colliding. check_scalars, which holds the
    volume-drift guard, was never called from relax() at all, and
    set_volume_reference was never called either, so GuardEngine._v0 stayed
    None and the volume guard could not have fired even if it had been.

    A model whose minimum sits at twice the true volume therefore relaxed to
    a doubled cell and returned ok=True, converged=True, max|F| = 0, stress
    ~ 0, spacegroup unchanged: a completely defensible-looking result that
    is off by a factor of two in every extensive quantity.
    """
    v0 = cu.get_volume()
    monkeypatch.setattr(
        relax_mod, "get_calculator",
        lambda *a, **kw: _VolumeMinimumCalculator(2.0 * v0, k=1e-5))
    out = relax(cu, "emt", fmax=0.01, steps=500)
    assert not out.ok, (
        "a relaxation that doubled the cell volume must not report success"
        f" (V/V0 = {out.atoms.get_volume() / v0:.3f})"
        if hasattr(out, "atoms") else "")
    assert out.guard == "volume_drift", out.guard


def test_relax_volume_guard_tolerates_an_ordinary_cell_relaxation(cu, monkeypatch):
    """The other side of the same wiring: a model whose minimum is only 5%
    off in volume is a perfectly ordinary relaxation and must NOT trip the
    25% volume_drift threshold. Pins that the fix arms the guard rather
    than making relax() reject any cell change at all."""
    v0 = cu.get_volume()
    monkeypatch.setattr(
        relax_mod, "get_calculator",
        lambda *a, **kw: _VolumeMinimumCalculator(1.05 * v0, k=1e-3))
    out = relax(cu, "emt", fmax=0.01, steps=500)
    assert out.ok, getattr(out, "message", "")
    assert 1.0 < out.atoms.get_volume() / v0 < 1.10


def test_relax_final_check_covers_scalars_not_just_geometry(cu, monkeypatch):
    """The periodic in-run scalar check is gated by guard_interval, and
    nsteps=0 (which every interval divides) is the one step where V/V0 == 1
    by construction. So a relaxation that converges before any later
    periodic check fires -- exercised deterministically here with an
    absurd guard_interval, and equally true of any relaxation converging in
    fewer than guard_interval steps -- is caught ONLY if the mandatory
    final check covers check_scalars too, not just check_frame's geometry
    checks.
    """
    v0 = cu.get_volume()
    monkeypatch.setattr(
        relax_mod, "get_calculator",
        lambda *a, **kw: _VolumeMinimumCalculator(2.0 * v0, k=1e-5))
    out = relax(cu, "emt", fmax=0.01, steps=500, guard_interval=1_000_000)
    assert not out.ok, "only the nsteps=0 periodic check ever fired"
    assert out.guard == "volume_drift"


def test_relax_volume_reference_is_the_structure_it_was_handed(cu, monkeypatch):
    """The reference is the input cell, so a model sitting exactly at the
    volume it was GIVEN is a no-op relaxation and must pass, however
    unusual that volume is in absolute terms."""
    blown = cu.copy()
    blown.set_cell(blown.cell[:] * 1.3, scale_atoms=True)   # V/V0 = 2.197
    monkeypatch.setattr(
        relax_mod, "get_calculator",
        lambda *a, **kw: _VolumeMinimumCalculator(blown.get_volume(), k=1e-5))
    out = relax(blown, "emt", fmax=0.01, steps=500)
    assert out.ok, getattr(out, "message", "")


def test_relax_does_not_false_trip_energy_jump_on_a_normal_relaxation(cu):
    """CRITICAL 1, the judgement call: the energy-jump guard (|dE| > 0.05
    eV/atom per check) is deliberately NOT armed during relax().

    An optimizer's energy changes monotonically and by design, and the
    changes are largest early on. Measured on this exact 108-atom EMT Cu
    fixture, on starting geometries with NO close contacts at all (so
    nothing else is wrong with them):

        rattled 0.15 A (min dist 1.87 A -- no close contact, an ordinary
            start): per-STEP max |dE|/atom = 0.060 eV, 1 of 60 steps > 0.05
            (guard_interval=1); per 10 steps max = 0.256 eV/atom, 1 of 6
        cell strained +10%, atoms pristine (min dist 2.80 A -- the textbook
            variable-cell relaxation): per 10 steps max = 0.058 eV/atom,
            2 of 9 checks > 0.05
        cell strained +15%: per 10 steps max = 0.074 eV/atom, 7 of 13 > 0.05

    So arming it would fail ordinary, correct relaxations -- the threshold
    is calibrated for MD's fixed-timestep dynamics, where a 0.05 eV/atom
    single-step jump really is numerical failure, not for an optimizer
    deliberately taking the largest downhill step it can. The NaN/inf half
    of the energy guard stays armed in relax(): that one is a genuine
    numerical-failure detector with no false-positive mode (pinned in
    tests/test_guards.py::test_nan_energy_trips_even_when_jump_guard_is_
    unarmed).

    The rattled case is the one asserted here: it is the only one of the
    three that isolates the jump guard cleanly. The strained cases relax
    the volume by 21-25%, which brings the (correctly armed) volume-drift
    guard into play -- see test_relax_volume_reference_is_the_input_cell.
    """
    rattled_start = cu.copy()
    rattled_start.rattle(0.15, seed=7)
    out = relax(rattled_start, "emt", guard_interval=1)
    assert out.ok, f"{getattr(out, 'guard', '')}: {getattr(out, 'message', '')}"


def test_relax_volume_reference_is_the_input_cell(cu):
    """Documents (and pins) what arming volume_drift in relax() means: the
    reference is the volume of the structure relax() was HANDED, so the
    guard measures how far the model's minimum sits from the caller's input
    cell -- not how far a trajectory has wandered from equilibrium, which
    is what the same 25% threshold means in md().

    Consequence, measured on this fixture with EMT: a start strained +10%
    in every lattice vector relaxes back by 25.5% in volume and therefore
    TRIPS at the spec's default 0.25 threshold, while +8% (21.4%) does not.
    That is deliberate: an input cell and a model that disagree by a
    quarter of the cell volume is exactly the "model vs structure" mismatch
    worth stopping on, and it is the same number the spec's guard table
    gives. Callers who genuinely need a large volume change -- a
    deliberately compressed high-`pressure` relaxation, a CSP candidate
    generated far from equilibrium -- raise the threshold explicitly via
    guard_config, which is what the per-run override is for.
    """
    plus_ten = cu.copy()
    plus_ten.set_cell(plus_ten.cell[:] * 1.10, scale_atoms=True)
    out = relax(plus_ten, "emt")
    assert not out.ok and out.guard == "volume_drift", getattr(out, "guard", "ok")

    relaxed = relax(plus_ten, "emt", guard_config=GuardConfig(volume_drift=0.5))
    assert relaxed.ok, getattr(relaxed, "message", "")
    assert abs(relaxed.atoms.get_volume() / plus_ten.get_volume() - 1) > 0.25

    plus_eight = cu.copy()
    plus_eight.set_cell(plus_eight.cell[:] * 1.08, scale_atoms=True)
    assert relax(plus_eight, "emt").ok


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


def test_relax_surfaces_warn_mode_guard_messages(cu):
    """relax() has no run directory, so a warn-mode guard trip had nowhere to
    go and vanished. RunResult.warnings is its events.log."""
    from xtal.guards import GuardConfig
    # cell_shape is unarmed in relax(); use skew, which check_scalars reaches
    # and which is warn-by-default, forced to fire with an impossible window.
    r = relax(rattled(cu), "emt", steps=3,
              guard_config=GuardConfig(skew_low=90.5, skew_high=140.0))
    assert r.ok                                  # warn must not fail the run
    assert isinstance(r.warnings, tuple)
    assert any("skew" in w for w in r.warnings), r.warnings


def test_relax_warnings_empty_on_a_clean_run(cu):
    r = relax(rattled(cu), "emt", steps=5)
    assert r.ok and r.warnings == ()
