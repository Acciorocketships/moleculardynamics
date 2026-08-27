"""Variable-cell relaxation: FrechetCellFilter + FIRE, symmetry reporting, guards."""
from __future__ import annotations
from ase import Atoms
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from .guards import GuardConfig, GuardEngine
from .models import get_calculator, get_spec
from .results import Provenance, RunFailure, RunResult, guard_scalar_row
from .structure import spacegroup_of, standard_cell, without_fixcom
from .units import to_ase_pressure, to_gpa


class _GuardStop(Exception):
    """Raised inside the optimizer's attached observer to abort opt.run().

    ASE does not swallow exceptions raised in attached observers -- they
    propagate straight out of Dynamics.run() (confirmed empirically; see
    task-7-report.md). relax() catches this one exception type at the call
    site and converts it into a RunFailure; anything else keeps propagating
    as a genuine programming error.
    """

    def __init__(self, trip):
        self.trip = trip


def as_atoms(x) -> Atoms:
    """Coerce an Atoms or a RunResult into a plain, detached Atoms copy."""
    return x.atoms.copy() if hasattr(x, "atoms") else x.copy()


def relax(x, model: str, *, fmax: float = 0.01, steps: int = 1000,
          cell: bool = True, fix_symmetry: bool = False, pressure: float = 0.0,
          d3: bool = False, device: str = "cpu", dtype: str = "float64",
          guard_config: GuardConfig | None = None,
          guard_interval: int = 10) -> RunResult | RunFailure:
    """Variable- (or fixed-) cell geometry optimization with physicality guards.

    Accepts either a raw Atoms structure or a previous RunResult (so a
    relax() output can be fed straight back into relax() -- e.g. to check
    idempotence, or to chain relax -> dynamics -> relax).

    `pressure` is the user-facing target hydrostatic pressure in GPa; it is
    converted to ASE's internal eV/A^3 via units.to_ase_pressure before it
    ever reaches FrechetCellFilter. Never hardcode the conversion here.

    relax() never resizes the input: if the cell is too small for `model`'s
    interaction cutoff (perpendicular width < 2*cutoff + margin), the
    `min_image` guard trips and a RunFailure is returned rather than
    silently relaxing (and reporting energy/forces/stress for) a different,
    larger structure than the one you passed in -- energy is extensive, so
    a silent supercell would silently change every extensive quantity in
    the result. If you hit this, either load the structure with
    `structure.load(path, cutoff=...)` (which auto-supercells at load time,
    where it's explicit and provenance-visible) or call
    `structure.make_supercell(atoms, reps)` yourself before calling relax()
    -- relax() detects undersized cells, it does not repair them.

    Guards (spec section 9) run every `guard_interval` optimizer steps and
    once more, unconditionally, on the final geometry. Active here:
    min_image, close_contact, force and coordination (geometry, via
    GuardEngine.check_frame) plus volume_drift, com_drift, skew and the
    NaN/inf energy check (scalars, via check_scalars). The volume
    reference is the volume of the structure relax() was handed. The only
    guard NOT armed is the per-step energy-JUMP check: an optimizer's
    energy changes monotonically and by design, and arming it rejects
    correct relaxations (see GuardEngine._energy_jump_armed for the
    measured rates). com_drift is armed but structurally inert -- an
    optimizer has no physical velocities, so relax() reports com_speed as
    exactly 0.0.
    """
    cfg = guard_config or GuardConfig()
    atoms = standard_cell(as_atoms(x))
    # relax() must never inherit an active FixCom left over from a prior
    # md() call (init_velocities=True) on this same structure -- it never
    # sets one of its own, but Atoms.copy() and the trajectory/extxyz
    # round-trip both carry a stale one forward otherwise. See
    # structure.without_fixcom for why that's not cosmetic.
    atoms = without_fixcom(atoms)

    provenance = Provenance.collect(
        atoms, model=model,
        params={"op": "relax", "fmax": fmax, "steps": steps, "cell": cell,
                "fix_symmetry": fix_symmetry, "pressure": pressure, "d3": d3,
                # Which guards were armed, at what thresholds, and how
                # often they ran. Without these a fully guarded relaxation
                # and a completely unguarded one produce byte-identical
                # provenance (review CRITICAL 3).
                "guard_config": cfg.to_provenance(),
                "guard_interval": guard_interval},
        seed=None, device=device, dtype=dtype)
    sg_before = spacegroup_of(atoms)
    atoms.calc = get_calculator(model, device=device, dtype=dtype, d3=d3)

    if fix_symmetry:
        atoms.set_constraint(FixSymmetry(atoms))

    target = FrechetCellFilter(atoms, scalar_pressure=to_ase_pressure(pressure)) \
        if cell else atoms
    opt = FIRE(target, logfile=None)

    # cutoff is a static property of the model (not calculator state), so
    # get_spec (registry lookup) is the right call here -- get_calculator
    # already ran above to actually attach the calculator to atoms.
    engine = GuardEngine(cfg, cutoff=get_spec(model).cutoff,
                         temperature_K=0.0, atoms0=atoms)
    # Arms the volume-drift guard against the structure the caller handed
    # us. Without this GuardEngine._v0 stays None and volume_drift can
    # never fire -- and a cell blowing up is spec section 9's canonical
    # uMLIP instability, the one failure mode NONE of the geometry checks
    # in check_frame can see (min_image, close_contact, force and
    # coordination all detect a cell getting SMALLER or atoms colliding).
    # A model whose energy minimum sits at twice the true volume otherwise
    # relaxes there smoothly and returns converged=True with max|F| = 0,
    # stress ~ 0 and an unchanged space group (an isotropic expansion
    # breaks no symmetry) -- a result with nothing visibly wrong with it
    # and every extensive quantity off by 2x. The energy-JUMP guard is
    # deliberately NOT armed here; see GuardEngine._energy_jump_armed for
    # the measured false-trip rates that decided it.
    engine.set_volume_reference(atoms.get_volume())

    def _scalars(step: int):
        # com_speed=0.0: an optimizer has no physical velocities, so there
        # is no COM drift to measure (FIRE's internal velocity is a search
        # heuristic in generalized coordinates, never stored on `atoms`).
        return guard_scalar_row(atoms, com_speed=0.0)

    def _check():
        if opt.nsteps % guard_interval == 0:
            # Guards inspect the real Atoms object, not the FrechetCellFilter
            # wrapper -- the filter is an optimizer adapter (exposes forces/
            # stress as a combined generalized-coordinate vector), not a
            # structure; perpendicular widths, contact distances, and
            # coordination all need genuine positions/cell.
            trip = engine.check_scalars(opt.nsteps, _scalars(opt.nsteps))
            if trip is None:
                trip = engine.check_frame(opt.nsteps, atoms)
            if trip is not None:
                raise _GuardStop(trip)

    opt.attach(_check, interval=1)

    try:
        converged = opt.run(fmax=fmax, steps=steps)
    except _GuardStop as stop:
        return RunFailure(guard=stop.trip.guard, step=stop.trip.step,
                          message=stop.trip.message, atoms=atoms.copy(),
                          provenance=provenance)

    # The periodic in-run check above is gated by guard_interval and can
    # therefore miss the final geometry entirely: a relaxation that
    # converges in fewer than guard_interval steps only ever had its
    # nsteps=0 starting state inspected (0 % guard_interval == 0 for any
    # interval). Guards are the primary correctness mechanism, so the
    # structure we are about to report energy/forces/stress for must itself
    # be checked, unconditionally, regardless of the interval -- see
    # GuardEngine.check_final's docstring for why that requires bypassing
    # the coordination guard's normal persistence requirement.
    #
    # check_scalars is included in that mandatory final pass for exactly
    # the same reason: a relaxation that converges in fewer than
    # guard_interval steps (or starts already blown up and converges at
    # step 0) would otherwise have had its volume compared against the
    # reference only at nsteps=0, where V/V0 == 1 by construction and the
    # volume guard is trivially satisfied. Scalars first, then geometry --
    # the same order _Logger.__call__ uses in dynamics.py.
    final_trip = engine.check_scalars(opt.nsteps, _scalars(opt.nsteps))
    if final_trip is None:
        final_trip = engine.check_final(opt.nsteps, atoms)
    if final_trip is not None:
        return RunFailure(guard=final_trip.guard, step=final_trip.step,
                          message=final_trip.message, atoms=atoms.copy(),
                          provenance=provenance)

    sg_after = spacegroup_of(atoms)
    result_atoms = atoms.copy()
    result_atoms.info["spacegroup"] = sg_after
    return RunResult(
        atoms=result_atoms,
        energy=float(atoms.get_potential_energy()),
        forces=atoms.get_forces().copy(),
        stress_gpa=to_gpa(atoms.get_stress()),
        converged=bool(converged),
        steps=opt.nsteps,
        spacegroup_before=sg_before,
        spacegroup_after=sg_after,
        provenance=provenance,
        warnings=tuple(engine.warnings))
