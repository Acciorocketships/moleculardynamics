"""Thin argparse wrappers. Nothing exists here that the Python API lacks:
every subcommand loads a structure, calls the matching public function with
the matching default, and prints its result. Guard trips come back from
relax()/md() as RunFailure (never raised), so every subcommand below reports
them as a clean non-zero exit with a readable message -- not a traceback.

One deliberate deviation from structure.load()'s own default: `relax` and
`md` load with auto_supercell=False unless --supercell is passed, so an
undersized cell gets the same clean min_image refusal relax()/md() give,
rather than load()'s default of silently resizing before either function
ever sees the structure -- a silent resize here would make the CLI more
permissive than the API it wraps, on the exact same input. --supercell
opts back into load()'s convenience, and prints what it built (reps, atom
count) rather than relying on the warnings.warn() ensure_min_image already
emits, which no shell surfaces inline as part of normal command output.
"""
from __future__ import annotations
import argparse
import sys

_LEN_UNITS = {"a": "Å", "b": "Å", "c": "Å"}
_ANG_UNITS = {"alpha": "deg", "beta": "deg", "gamma": "deg"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xtal")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="available models and versions")
    p_info.add_argument("--verify", action="store_true",
                        help="actually construct each available calculator. Downloads weights and is slow, but it is the only check that catches a factory whose package imports while its API has moved.")

    p_relax = sub.add_parser("relax", help="variable-cell geometry optimization")
    p_relax.add_argument("structure")
    p_relax.add_argument("--model", required=True)
    p_relax.add_argument("--d3", action="store_true")
    p_relax.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"],
                       help="compute device (default cpu)")
    p_relax.add_argument("--dtype", default="float64", choices=["float64", "float32"],
                       help="float64 is the correctness baseline; float32 is ~1.75x "
                            "faster and conserves energy indistinguishably in NVE "
                            "(measured: drift 0.0054 vs 0.0055 meV/atom). Default "
                            "float64 for relax (tight force convergence), float32 "
                            "for md and validate.")
    p_relax.add_argument("--fix-symmetry", action="store_true")
    p_relax.add_argument("--fmax", type=float, default=0.01)
    p_relax.add_argument("--supercell", action="store_true",
                         help="auto-build a supercell if the cell is too "
                              "small for the model's cutoff (default: "
                              "refuse with a min_image error, matching "
                              "relax()'s own default)")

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
    p_md.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"],
                       help="compute device (default cpu)")
    p_md.add_argument("--dtype", default="float32", choices=["float64", "float32"],
                       help="float64 is the correctness baseline; float32 is ~1.75x "
                            "faster and conserves energy indistinguishably in NVE "
                            "(measured: drift 0.0054 vs 0.0055 meV/atom). Default "
                            "float64 for relax (tight force convergence), float32 "
                            "for md and validate.")
    p_md.add_argument("--supercell", action="store_true",
                      help="auto-build a supercell if the cell is too "
                           "small for the model's cutoff (default: refuse "
                           "with a min_image error, matching md()'s own "
                           "default)")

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

    p_val.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"],
                       help="compute device (default cpu)")
    p_val.add_argument("--dtype", default="float32", choices=["float64", "float32"],
                       help="float64 is the correctness baseline; float32 is ~1.75x "
                            "faster and conserves energy indistinguishably in NVE "
                            "(measured: drift 0.0054 vs 0.0055 meV/atom). Default "
                            "float64 for relax (tight force convergence), float32 "
                            "for md and validate.")
    p_sc = sub.add_parser("scorecard", help="merge validation JSONs into a table")
    p_sc.add_argument("jsons", nargs="+")
    p_sc.add_argument("--out", default=None)

    return parser


def _load_for_cli(path, model, *, supercell: bool):
    """Shared `relax`/`md` load step: load(cutoff=..., auto_supercell=
    supercell), reporting either a clean min_image refusal or (with
    --supercell) exactly what got built.

    Passing auto_supercell straight through -- rather than always taking
    load()'s default (True) -- is the fix: the CLI used to call
    load(args.structure, cutoff=...) with no auto_supercell argument at
    all, so it silently built a supercell in cases where relax()/md()
    themselves refuse the identical undersized cell with a clean
    RunFailure. That made the CLI materially more permissive than the
    Python API it claims to be a thin wrapper over -- same command, same
    structure, different outcome depending only on which interface you
    used.

    Returns (atoms, None) on success, or (None, exit_code) if the caller
    should return that code immediately (a readable message has already
    been printed, no traceback).

    Whether THIS call built a supercell is determined by comparing a
    cutoff-free read of the same file against the actual (possibly
    cutoff-expanded) result, NOT by reading atoms.info["supercell_reps"]
    off the returned atoms. That key is set by structure.ensure_min_image
    and is ordinary Atoms.info -- it round-trips through ase.io.write/read
    on .extxyz. md() writes its resolved atoms (supercell already applied)
    to its own run_dir/input.extxyz, so feeding a prior run's own output
    back into `xtal md/relax --supercell` produced a structure that
    already carries a stale supercell_reps on disk -- and this function
    used to report a supercell "built" even on a call that resized
    nothing, because the key was never cleared and never re-derived from
    what THIS call actually did. Comparing atom counts (and, for the
    reps themselves, cell-vector lengths) between the two reads is immune
    to that: it reflects only what this specific load did, regardless of
    what the file happened to arrive carrying.
    """
    from .structure import load, CellTooSmallError
    from .models import get_spec
    try:
        atoms = load(path, cutoff=get_spec(model).cutoff,
                    auto_supercell=supercell)
    except CellTooSmallError as exc:
        # Mirror relax()/md()'s own RunFailure report below (`FAILED
        # guard=... step=...: ...`) so a refusal at load time reads the
        # same as a refusal from the guard engine itself -- the user
        # should not have to learn a second failure format for what is,
        # from their side, the exact same min_image refusal.
        print(f"FAILED guard=min_image step=0: {exc}")
        return None, 1
    if supercell:
        raw = load(path)  # no cutoff -> ensure_min_image never runs
        if len(atoms) != len(raw):
            reps = tuple(int(round(r)) for r in
                        atoms.cell.lengths() / raw.cell.lengths())
            print(f"supercell built: reps={reps} -> {len(atoms)} atoms "
                 f"(was {len(raw)})")
    return atoms, None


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
            if getattr(args, "verify", False) and name in avail:
                from .models import verify_model
                err = verify_model(name)
                status += "  [factory OK]" if not err else f"  [FACTORY BROKEN: {err[:70]}]"
            print(f"{name:12s} cutoff={spec.cutoff:.1f} Å "
                  f"dispersion={spec.dispersion:9s} {status}")
        return 0

    if args.cmd == "relax":
        from .relax import relax
        atoms, code = _load_for_cli(args.structure, args.model,
                                    supercell=args.supercell)
        if code is not None:
            return code
        r = relax(atoms, args.model, fmax=args.fmax, d3=args.d3,
                  device=args.device, dtype=args.dtype,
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
        atoms, code = _load_for_cli(args.structure, args.model,
                                    supercell=args.supercell)
        if code is not None:
            return code
        out = md(atoms, args.model, ensemble=args.ensemble, T=args.T, P=args.P,
                 steps=args.steps, warmup_steps=args.warmup_steps,
                 sample_interval=args.sample_interval, seed=args.seed, d3=args.d3,
                 device=args.device, dtype=args.dtype)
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
                                 seed=DEFAULT_SEED if args.seed is None else args.seed,
                                 md_kwargs={"device": args.device,
                                            "dtype": args.dtype})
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
