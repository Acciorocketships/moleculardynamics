"""Variable-cell relaxation: FrechetCellFilter + FIRE, symmetry reporting, guards."""
from __future__ import annotations
from ase import Atoms
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from .guards import GuardConfig, GuardEngine
from .models import get_calculator, get_spec
from .results import Provenance, RunFailure, RunResult
from .structure import ensure_min_image, spacegroup_of, standard_cell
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
    """
    cfg = guard_config or GuardConfig()
    atoms = standard_cell(as_atoms(x))

    # Minimum-image safety is normally established at structure.load() time
    # (see structure.ensure_min_image), but callers commonly hand relax()
    # raw Atoms that never went through load() -- exactly what the test
    # suite's `cu` fixture does. The design intends the same check to run
    # "at operation entry" in that case. It is only safe to auto-supercell
    # here when the cell is free to grow (cell=True); a cell=False request
    # is an explicit instruction to leave the cell exactly as given, so an
    # undersized fixed cell is correctly left for the min_image guard below
    # to flag rather than silently resized against the caller's intent.
    if cell:
        atoms = ensure_min_image(atoms, get_spec(model).cutoff,
                                 margin=cfg.min_width_margin, auto=True)

    provenance = Provenance.collect(
        atoms, model=model,
        params={"op": "relax", "fmax": fmax, "steps": steps, "cell": cell,
                "fix_symmetry": fix_symmetry, "pressure": pressure, "d3": d3},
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

    def _check():
        if opt.nsteps % guard_interval == 0:
            # Guards inspect the real Atoms object, not the FrechetCellFilter
            # wrapper -- the filter is an optimizer adapter (exposes forces/
            # stress as a combined generalized-coordinate vector), not a
            # structure; perpendicular widths, contact distances, and
            # coordination all need genuine positions/cell.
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
        provenance=provenance)
