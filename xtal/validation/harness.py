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


def _cell_err_pct(cellpar, reference) -> float:
    cp, ref = np.asarray(cellpar, float), np.asarray(reference, float)
    return float(np.max(np.abs(cp[:3] / ref[:3] - 1.0)) * 100.0)


def validate_structure(model: str, entry: ReferenceEntry, *,
                       md_steps: int = 20_000, md_kwargs: dict | None = None,
                       out_dir="scorecard") -> dict:
    from ..dynamics import md
    from ..models import get_spec
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"model": model, "structure": entry.name, "guard": None,
              "relax_converged": None, "relax_cell_err_pct": None,
              "md_status": None, "md_cell_err_pct": None}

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

    reference = entry.expected_cellpar or tuple(atoms.cell.cellpar())

    try:
        r = relax(atoms, model)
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
        report["relax_cell_err_pct"] = _cell_err_pct(r.cell_parameters, reference)
        out = md(r, model, ensemble="NPT", T=300.0, P=0.0, steps=md_steps,
                 name=f"val-{model}-{entry.name}", **(md_kwargs or {}))
        if isinstance(out, Trajectory):
            stats = out.lattice_parameters()
            means = [stats[k][0] for k in ("a", "b", "c", "alpha", "beta", "gamma")]
            report.update(md_status="completed",
                          md_cell_err_pct=_cell_err_pct(means, reference))
        else:
            report.update(md_status="failed", guard=out.guard)

    return _write()


def run_validation(models: list[str], tag: str = "smoke",
                   out_dir="scorecard", md_steps: int = 20_000) -> list[dict]:
    """Run every (model, structure) pair for `tag`, one JSON each.

    Neither an uninstalled model nor a missing reference CIF aborts the
    batch -- validate_structure() catches each per pair and records an
    "unavailable" or "missing_reference" row instead, so every other
    (model, structure) pair still gets a chance to run.
    """
    return [validate_structure(m, e, md_steps=md_steps, out_dir=out_dir)
            for m in models for e in get_references(tag)]


def merge_scorecard(json_paths, out_path=None) -> str:
    rows = [json.loads(Path(p).read_text()) for p in json_paths]
    rows.sort(key=lambda r: (r["structure"], r["model"]))
    lines = ["| structure | model | relax err % | MD status | MD err % | guard |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        fmt = lambda v: "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
        lines.append(f"| {r['structure']} | {r['model']} | "
                     f"{fmt(r['relax_cell_err_pct'])} | {fmt(r['md_status'])} | "
                     f"{fmt(r['md_cell_err_pct'])} | {fmt(r['guard'])} |")
    table = "\n".join(lines)
    if out_path:
        Path(out_path).write_text(table + "\n")
    return table
