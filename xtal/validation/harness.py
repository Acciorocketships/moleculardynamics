"""Validation harness: runs the SAME public API users call, nothing private.

Writes one JSON per (model, structure) rather than a single combined file:
the ML potential packages this project targets (mace-torch, chgnet,
orb-models, mattersim, ...) have conflicting dependencies and may need to be
installed in separate environments, so a single process can typically only
import one of them at a time. Per-model JSON lets merge_scorecard() combine
results produced across those separate environments after the fact.

validate_structure()'s guard configuration for its md() call flows through
its existing `md_kwargs` dict (forwarded verbatim to dynamics.md(), which
already accepts a `guard_config` keyword) -- there is no separate top-level
parameter for it. No override is needed for this project's own bulk-Cu
fixtures (Task 15): the coordination guard counts only metal<->non-metal
(ligand) neighbours, so an elemental-metal reference structure like
`cu_test` has no ligands to lose or gain and the guard is structurally
inert to it -- md_kwargs is available for a real caller's own guard
tuning, not to work around this guard.

Cell comparisons are supercell-aware: load_reference() expands a structure
to satisfy the requesting model's minimum-image requirement and records the
repetition in atoms.info["supercell_reps"], and every comparison here
divides the loaded a, b, c by it before scoring against the DEPOSITED
single-cell expected_cellpar. Skipping that step reports the expansion
factor itself as error (mgo loads as 3x3x3 at 12.636 A against a deposited
4.212 A: 200%).

Because most machines only ever have a subset of those ML potential
packages installed, validate_structure() catches the ModuleNotFoundError
from an uninstalled model's get_calculator() call (raised deep inside
relax()) and records it as an "unavailable" row instead of letting it
propagate. That is what keeps run_validation()'s batch over a --models
list going past whichever uninstalled model happens to sort first, instead
of dying on it and silently never running anything after it -- the normal
case on a partially-provisioned machine, not an edge case. Deliberately
narrow (ModuleNotFoundError, not the broader ImportError): a package that
IS present but broken -- e.g. installed against an incompatible torch,
raising a plain ImportError from somewhere inside its own import chain --
is a real problem with this environment and should surface loudly, not get
filed under the same "routine, expected" status as "not installed here".

Symmetrically, validate_structure() also catches the FileNotFoundError
load_reference() raises for any reference entry whose CIF hasn't been
curated yet (see xtal/validation/data/README.md -- as of this writing,
every source="cod" entry is in that state) and records a distinct
"missing_reference" row instead of propagating. This is a different
condition from "unavailable" -- the model would work fine, it's the
reference data that's absent -- so it gets its own status string rather
than reusing "unavailable"; a caller needs to be able to tell "install the
package" apart from "curate the CIF" at a glance.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from ..relax import relax
from ..results import Trajectory
from .references import ReferenceEntry, get_references, load_reference


#: Default seed for the validation MD. Fixed, not None: md(seed=None) draws
#: from OS entropy, which made the headline md_cell_err_pct move 42% between
#: identical invocations (0.4599 vs 0.3248) and produced one observed flaky
#: test. A scorecard row that cannot be reproduced is not evidence. Callers
#: who want a different draw pass `seed=` explicitly; either way the value
#: used is recorded in the row AND in the run's own provenance.json.
DEFAULT_SEED = 20260815


def _cell_err_pct(cellpar, reference, reps=(1, 1, 1)) -> float:
    """Max |Δlength|/length over a, b, c, in percent.

    `reps` is the supercell repetition that loading actually applied (see
    structure.ensure_min_image, which records it in
    atoms.info["supercell_reps"]). The loaded lengths are divided by it
    before comparison, because `reference` is always the DEPOSITED SINGLE
    cell. Without this, every reference big enough to need expansion
    reports its expansion factor as error -- mgo loads as 3x3x3 at 12.636 A
    against a deposited 4.212 A and scores 200%.

    Angles are handled by _angle_err_deg, not here: a percentage on an
    angle is meaningless (and supercelling leaves angles untouched).
    """
    cp = np.asarray(cellpar, float)[:3] / np.asarray(reps, float)
    ref = np.asarray(reference, float)[:3]
    return float(np.max(np.abs(cp / ref - 1.0)) * 100.0)


def _angle_err_deg(cellpar, reference) -> float:
    """Max |Δangle| over alpha, beta, gamma, in ABSOLUTE DEGREES.

    Reported alongside the length error because _cell_err_pct sliced
    cp[:3] and ignored angles entirely -- a model that holds a, b, c while
    shearing the cell scored as passing. Degrees rather than percent: a
    percentage on an angle near 90 says nothing useful about how distorted
    the cell is, and one near 0 is unbounded. Supercelling never changes an
    angle, so there is no `reps` correction to make.
    """
    cp = np.asarray(cellpar, float)[3:6]
    ref = np.asarray(reference, float)[3:6]
    return float(np.max(np.abs(cp - ref)))


def _within(err, tolerance):
    """Explicit pass/fail against a tolerance; None passes through as None
    (the quantity was never measured, which is not the same as failing).

    ReferenceEntry.tolerance_pct used to be consumed nowhere at all, so
    spec section 15's "within 3%" was never actually evaluated by the tool
    that exists to evaluate it -- every scorecard reader had to eyeball the
    numbers against a threshold the table itself already carried.
    """
    return None if err is None else bool(err <= tolerance)


def validate_structure(model: str, entry: ReferenceEntry, *,
                       md_steps: int = 20_000, md_kwargs: dict | None = None,
                       relax_kwargs: dict | None = None,
                       seed: int = DEFAULT_SEED, out_dir="scorecard") -> dict:
    from ..dynamics import md
    from ..models import get_spec
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_kwargs = dict(md_kwargs or {})
    # The relax leg needs its own knobs: it is a different computation
    # with different precision needs (tight forces) and its own cost.
    # Without this the batch entry point could configure the MD leg and
    # not the relaxation that precedes it.
    relax_kwargs = dict(relax_kwargs or {})
    seed = md_kwargs.pop("seed", seed)
    # Simulate at the temperature the reference was MEASURED at, not a
    # hardcoded 300 K -- otherwise the comparison carries a thermal
    # expansion offset that has nothing to do with the model.
    temperature = md_kwargs.pop("T", entry.temperature_K)

    report = {"model": model, "structure": entry.name, "guard": None,
              "relax_converged": None, "relax_cell_err_pct": None,
              "relax_angle_err_deg": None, "relax_within_tolerance": None,
              "md_status": None, "md_cell_err_pct": None,
              "md_angle_err_deg": None, "md_within_tolerance": None,
              "tolerance_pct": entry.tolerance_pct,
              "tolerance_deg": entry.tolerance_deg,
              "supercell_reps": None, "seed": seed, "run_dir": None}

    def _write(**updates) -> dict:
        report.update(**updates)
        (out_dir / f"{model}__{entry.name}.json").write_text(json.dumps(report, indent=2))
        return report

    try:
        atoms = load_reference(entry, cutoff=get_spec(model).cutoff)
    except FileNotFoundError as exc:
        # This entry's CIF hasn't been curated into the repo yet (every
        # source="cod" entry, as of this writing -- see
        # xtal/validation/data/README.md). Not this model's problem and
        # not fatal to the rest of the batch: record it and move on, same
        # spirit as the unavailable-model handling below, but a distinct
        # status -- "the reference data is missing" is a different problem
        # from "the model package is missing", and a caller needs to be
        # able to tell them apart.
        return _write(md_status="missing_reference", guard=str(exc))

    # What loading actually applied, so the comparison can divide it back
    # out (see _cell_err_pct). `reference` is the deposited SINGLE cell:
    # either the table's own value or -- when the entry has none -- the
    # cell read from the CIF, itself divided by the same reps so the two
    # sources mean the same thing.
    reps = tuple(atoms.info.get("supercell_reps", (1, 1, 1)))
    report["supercell_reps"] = list(reps)
    if entry.expected_cellpar is not None:
        reference = tuple(entry.expected_cellpar)
    else:
        loaded = atoms.cell.cellpar()
        reference = tuple(loaded[:3] / np.asarray(reps, float)) + tuple(loaded[3:])

    def _score(prefix: str, cellpar) -> None:
        err = _cell_err_pct(cellpar, reference, reps)
        ang = _angle_err_deg(cellpar, reference)
        report[f"{prefix}_cell_err_pct"] = err
        report[f"{prefix}_angle_err_deg"] = ang
        report[f"{prefix}_within_tolerance"] = bool(
            _within(err, entry.tolerance_pct)
            and _within(ang, entry.tolerance_deg))

    try:
        r = relax(atoms, model, **relax_kwargs)
    except ModuleNotFoundError as exc:
        # The requested model's package (mace-torch, chgnet, orb-models,
        # mattersim, ...) isn't importable in THIS environment -- these
        # packages pin conflicting torch versions and are routinely
        # installed in separate environments (see module docstring), so
        # "not installed here" is an expected, ordinary outcome, not a
        # crash. get_spec above is a pure registry lookup that never
        # imports the model's package, so the import failure can only
        # originate here, inside relax() -> get_calculator() ->
        # spec.make(). Recording it as an "unavailable" row and returning
        # (rather than letting the exception propagate) is what lets
        # run_validation()'s list comprehension keep going through the
        # rest of a --models list instead of dying on whichever uninstalled
        # model happens to sort first -- exactly the batch this per-(model,
        # structure) JSON layout exists to support merging back together
        # later via merge_scorecard(), once each model's own environment
        # has produced its own JSONs. Deliberately NOT the broader
        # ImportError: a package that's present but broken (e.g. built
        # against an incompatible torch) should surface loudly as a real
        # problem, not get silently filed under "routine, not installed".
        return _write(md_status="unavailable", guard=str(exc))

    if not r.ok:
        report.update(md_status="failed", guard=r.guard)
    else:
        report["relax_converged"] = r.converged
        _score("relax", r.cell_parameters)
        out = md(r, model, ensemble="NPT", T=temperature, P=0.0, steps=md_steps,
                 name=f"val-{model}-{entry.name}", seed=seed, **md_kwargs)
        # str(), not Path: this goes straight into JSON. Recorded so a row
        # can be traced to the provenance.json that carries the full
        # parameter set (same pattern as ExpansionResult.run_dirs).
        report["temperature_K"] = temperature
        # str(None) is the string "None", which lands in JSON as "None"
        # rather than null and silently poisons any consumer that checks for
        # a missing run directory.
        _rd = getattr(out, "run_dir", None)
        report["run_dir"] = str(_rd.path) if _rd is not None else None
        if isinstance(out, Trajectory):
            stats = out.lattice_parameters()
            means = [stats[k][0] for k in ("a", "b", "c", "alpha", "beta", "gamma")]
            report["md_status"] = "completed"
            _score("md", means)
        else:
            report.update(md_status="failed", guard=out.guard)

    return _write()


def run_validation(models: list[str], tag: str = "smoke",
                   out_dir="scorecard", md_steps: int = 20_000,
                   seed: int = DEFAULT_SEED,
                   md_kwargs: dict | None = None,
                   relax_kwargs: dict | None = None) -> list[dict]:
    """Run every (model, structure) pair for `tag`, one JSON each.

    Neither an uninstalled model nor a missing reference CIF aborts the
    batch -- validate_structure() catches each per pair and records an
    "unavailable" or "missing_reference" row instead, so every other
    (model, structure) pair still gets a chance to run.
    """
    return [validate_structure(m, e, md_steps=md_steps, out_dir=out_dir, seed=seed,
                              md_kwargs=md_kwargs,
                              relax_kwargs=relax_kwargs)
            for m in models for e in get_references(tag)]


def merge_scorecard(json_paths, out_path=None) -> str:
    """Merge per-(model, structure) JSONs into one Markdown table.

    Every error column is paired with an explicit PASS/FAIL verdict
    against that entry's own tolerances (spec section 15: lengths within
    tolerance_pct, angles within tolerance_deg) -- the tolerances used to
    sit in the reference table unread, leaving the reader to compare
    numbers against a threshold by eye. Rows written before those fields
    existed still render (missing keys read as None -> "-").
    """
    rows = [json.loads(Path(p).read_text()) for p in json_paths]
    rows.sort(key=lambda r: (r["structure"], r["model"]))
    lines = ["| structure | model | relax err % | relax dang deg | relax | "
             "MD status | MD err % | MD dang deg | MD | seed | guard |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]

    def fmt(v):
        if v is None:
            return "-"
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    def verdict(v):
        return "-" if v is None else ("PASS" if v else "FAIL")

    for r in rows:
        lines.append(
            f"| {r['structure']} | {r['model']} | "
            f"{fmt(r['relax_cell_err_pct'])} | "
            f"{fmt(r.get('relax_angle_err_deg'))} | "
            f"{verdict(r.get('relax_within_tolerance'))} | "
            f"{fmt(r['md_status'])} | {fmt(r['md_cell_err_pct'])} | "
            f"{fmt(r.get('md_angle_err_deg'))} | "
            f"{verdict(r.get('md_within_tolerance'))} | "
            f"{fmt(r.get('seed'))} | {fmt(r['guard'])} |")
    table = "\n".join(lines)
    if out_path:
        Path(out_path).write_text(table + "\n")
    return table
