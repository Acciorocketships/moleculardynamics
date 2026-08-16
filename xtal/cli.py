"""Thin argparse wrappers. Nothing exists here that the Python API lacks:
every subcommand loads a structure, calls the matching public function with
the matching default, and prints its result. Guard trips come back from
relax()/md() as RunFailure (never raised), so every subcommand below reports
them as a clean non-zero exit with a readable message -- not a traceback.
"""
from __future__ import annotations
import argparse
import sys

_LEN_UNITS = {"a": "Å", "b": "Å", "c": "Å"}
_ANG_UNITS = {"alpha": "deg", "beta": "deg", "gamma": "deg"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xtal")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="available models and versions")

    p_relax = sub.add_parser("relax", help="variable-cell geometry optimization")
    p_relax.add_argument("structure")
    p_relax.add_argument("--model", required=True)
    p_relax.add_argument("--d3", action="store_true")
    p_relax.add_argument("--fix-symmetry", action="store_true")
    p_relax.add_argument("--fmax", type=float, default=0.01)

    p_md = sub.add_parser("md", help="molecular dynamics")
    p_md.add_argument("structure")
    p_md.add_argument("--model", required=True)
    p_md.add_argument("--ensemble", default="NPT", choices=["NPT", "NVT", "NVE"])
    p_md.add_argument("--T", type=float, default=300.0)
    p_md.add_argument("--P", type=float, default=0.0)
    p_md.add_argument("--steps", type=int, default=50_000)
    p_md.add_argument("--warmup-steps", type=int, default=5_000)
    p_md.add_argument("--sample-interval", type=int, default=100)
    p_md.add_argument("--seed", type=int, default=None)
    p_md.add_argument("--d3", action="store_true")

    p_val = sub.add_parser("validate", help="run reference structures through a model")
    p_val.add_argument("--models", required=True, help="comma-separated")
    p_val.add_argument("--set", default="smoke", choices=["test", "smoke", "full"])
    p_val.add_argument("--out", default="scorecard")
    p_val.add_argument("--md-steps", type=int, default=20_000)
    p_val.add_argument("--seed", type=int, default=None,
                       help="MD seed for every row (default: the harness's "
                            "own fixed DEFAULT_SEED, so a scorecard is "
                            "reproducible); recorded in each row and in each "
                            "run's provenance.json")

    p_sc = sub.add_parser("scorecard", help="merge validation JSONs into a table")
    p_sc.add_argument("jsons", nargs="+")
    p_sc.add_argument("--out", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "info":
        from .models import MODELS, available_models, model_version
        avail = set(available_models())
        for name in sorted(MODELS):
            spec = MODELS[name]
            status = (f"available ({model_version(name)})" if name in avail
                      else "not installed")
            print(f"{name:12s} cutoff={spec.cutoff:.1f} Å "
                  f"dispersion={spec.dispersion:9s} {status}")
        return 0

    if args.cmd == "relax":
        from .relax import relax
        from .structure import load
        from .models import get_spec
        atoms = load(args.structure, cutoff=get_spec(args.model).cutoff)
        r = relax(atoms, args.model, fmax=args.fmax, d3=args.d3,
                  fix_symmetry=args.fix_symmetry)
        if not r.ok:
            print(f"FAILED guard={r.guard} step={r.step}: {r.message}")
            return 1
        print(f"converged={r.converged} steps={r.steps} energy={r.energy:.6f} eV")
        print(f"cell (a,b,c Å; alpha,beta,gamma deg) = {r.cell_parameters.round(4)}")
        print(f"stress = {r.stress_gpa.round(3)} GPa")
        print(f"spacegroup {r.spacegroup_before} -> {r.spacegroup_after}")
        return 0

    if args.cmd == "md":
        from .dynamics import md
        from .structure import load
        from .models import get_spec
        atoms = load(args.structure, cutoff=get_spec(args.model).cutoff)
        out = md(atoms, args.model, ensemble=args.ensemble, T=args.T, P=args.P,
                 steps=args.steps, warmup_steps=args.warmup_steps,
                 sample_interval=args.sample_interval, seed=args.seed, d3=args.d3)
        if not out.ok:
            print(f"FAILED guard={out.guard} step={out.step}: {out.message}")
            return 1
        print(f"completed: {out.run_dir.path}")
        for k, (mean, err) in out.lattice_parameters().items():
            unit = _LEN_UNITS.get(k) or _ANG_UNITS.get(k, "")
            print(f"  {k:6s} {mean:10.4f} +/- {err:.4f} {unit}")
        t_mean, t_err = out.temperature()
        print(f"  T      {t_mean:10.2f} +/- {t_err:.2f} K")
        return 0

    if args.cmd == "validate":
        from .validation.harness import DEFAULT_SEED, run_validation, merge_scorecard
        from pathlib import Path
        models = args.models.split(",")
        reports = run_validation(models, tag=args.set, out_dir=args.out,
                                 md_steps=args.md_steps,
                                 seed=DEFAULT_SEED if args.seed is None else args.seed)
        print(merge_scorecard(sorted(Path(args.out).glob("*.json")),
                              out_path=Path(args.out) / "scorecard.md"))
        # A model whose package isn't installed, or a reference CIF that
        # hasn't been curated, is recorded and skipped, not fatal (see
        # xtal/validation/harness.py) -- this batch is only a real failure
        # if NOTHING in it could actually be run.
        _DID_NOT_RUN = (None, "unavailable", "missing_reference")
        if not any(r.get("md_status") not in _DID_NOT_RUN for r in reports):
            print("nothing in this batch could be run (see the guard/status "
                  "column for why -- an uninstalled model package, a "
                  "missing reference CIF, or both)", file=sys.stderr)
            return 1
        return 0

    if args.cmd == "scorecard":
        from .validation.harness import merge_scorecard
        print(merge_scorecard(args.jsons, out_path=args.out))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
