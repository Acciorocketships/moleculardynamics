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
parameter for it. See tests/test_harness.py for the coordination-guard
workaround this project's bulk-Cu fixtures need, applied the same way here.

Because most machines only ever have a subset of those ML potential
packages installed, validate_structure() catches the ImportError from an
uninstalled model's get_calculator() call (raised deep inside relax()) and
records it as an "unavailable" row instead of letting it propagate. That is
what keeps run_validation()'s batch over a --models list going past
whichever uninstalled model happens to sort first, instead of dying on it
and silently never running anything after it -- the normal case on a
partially-provisioned machine, not an edge case.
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
    atoms = load_reference(entry, cutoff=get_spec(model).cutoff)
    reference = entry.expected_cellpar or tuple(atoms.cell.cellpar())

    report = {"model": model, "structure": entry.name, "guard": None,
              "relax_converged": None, "relax_cell_err_pct": None,
              "md_status": None, "md_cell_err_pct": None}

    try:
        r = relax(atoms, model)
    except ImportError as exc:
        # The requested model's package (mace-torch, chgnet, orb-models,
        # mattersim, ...) isn't importable in THIS environment -- these
        # packages pin conflicting torch versions and are routinely
        # installed in separate environments (see module docstring), so
        # "not installed here" is an expected, ordinary outcome, not a
        # crash. get_spec/model_version above are pure registry lookups
        # that never import the model's package, so the import failure can
        # only originate here, inside relax() -> get_calculator() ->
        # spec.make(). Recording it as an "unavailable" row and returning
        # (rather than letting the exception propagate) is what lets
        # run_validation()'s list comprehension keep going through the
        # rest of a --models list instead of dying on whichever uninstalled
        # model happens to sort first -- exactly the batch this per-(model,
        # structure) JSON layout exists to support merging back together
        # later via merge_scorecard(), once each model's own environment
        # has produced its own JSONs.
        report.update(md_status="unavailable", guard=str(exc))
        (out_dir / f"{model}__{entry.name}.json").write_text(json.dumps(report, indent=2))
        return report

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

    (out_dir / f"{model}__{entry.name}.json").write_text(json.dumps(report, indent=2))
    return report


def run_validation(models: list[str], tag: str = "smoke",
                   out_dir="scorecard", md_steps: int = 20_000) -> list[dict]:
    """Run every (model, structure) pair for `tag`, one JSON each.

    An uninstalled model does not abort the batch -- validate_structure()
    catches that per pair and records an "unavailable" row instead, so
    every other (model, structure) pair still gets a chance to run.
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
