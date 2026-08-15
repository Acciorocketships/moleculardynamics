# xtal

Crystal MD engine: ASE + swappable universal MLIPs. Flexible-cell NPT,
physicality guards, full provenance, validation scorecards.

`xtal` runs geometry relaxation and molecular dynamics on crystal structures
against any machine-learned interatomic potential (MLIP) that exposes an ASE
`Calculator`, plus the built-in EMT potential for fast, dependency-free
smoke testing. Every run is checked against a set of physicality guards
(volume drift, close contacts, energy jumps, coordination changes, ...) so a
model that fails by returning plausible-looking garbage — the normal MLIP
failure mode — is caught rather than silently reported as a result.

## Install

```bash
pip install -e ".[dev]"          # core + tests (EMT only)
pip install -e ".[mace]"         # + MACE-MP  (or: chgnet, orb, mattersim, d3)
```

Core install is `ase`, `numpy`, `spglib`, `pymatgen` plus the built-in EMT
calculator — nothing else, so `xtal` always has at least one working model
even with no MLIP package installed. `xtal info` lists every registered
model and marks each one `available`/`not installed` for the current
environment; it never errors just because a model isn't present.

MLIP packages (`mace-torch`, `chgnet`, `orb-models`, `mattersim`) each pin
their own `torch` build and commonly conflict with each other — installing
more than one or two into the same environment is often not possible. This
is expected, not a packaging bug: install different models into different
environments (venvs/conda envs) as needed, and see "Validate before
trusting" below for how results produced in separate environments get
merged back together afterward. `xtal validate` itself tolerates this: an
uninstalled model is recorded as unavailable and skipped, not fatal to the
rest of a `--models` batch.

## Quickstart

```python
from xtal import load, relax, md, thermal_expansion

s = load("my_compound.cif", cutoff=6.0)
opt = relax(s, "mace-mp")                       # variable-cell
print(opt.cell_parameters, opt.spacegroup_after)

traj = md(opt, "mace-mp", ensemble="NPT", T=300, steps=50_000, seed=1)
print(traj.lattice_parameters())                # (mean, err) per parameter

exp = thermal_expansion(s, "mace-mp", temperatures=(100, 200, 300, 400))
print(exp.alphas)
```

(Swap `"mace-mp"` for `"emt"` to run the same code with zero extra installs
— useful for trying the API before committing to an MLIP install.)

Failures return `RunFailure` (guard name, step, saved frame) — never a
plausible wrong number. Every run writes `runs/<name>/provenance.json`
(code versions, git commit, structure hash, full parameters) alongside its
trajectory and scalar log, so any result can be traced back to exactly what
produced it.

## CLI

The same operations are available from the shell; `xtal <cmd> --help` shows
full options. The CLI is a thin wrapper — every flag maps directly to a
Python API parameter, with the same default.

```bash
xtal info                                          # registered models + availability
xtal relax structure.cif --model emt
xtal md structure.cif --model emt --ensemble NVT --T 300 --steps 5000
xtal validate --models emt,mace-mp --set test       # --set smoke/full need curated CIFs, see below
xtal scorecard scorecard/*.json                    # re-merge JSONs into one table
```

A guard trip prints a short message (`FAILED guard=... step=... : ...`) and
exits non-zero — never a traceback.

## Validate before trusting

```bash
xtal validate --models mace-mp,chgnet --set smoke
```

This relaxes and runs 300 K NPT on each reference structure in the chosen
set, compares the resulting cell parameters against the deposited
experimental cell, and writes one JSON per (model, structure) plus a merged
Markdown scorecard — so before picking a model for real work you can check
it against evidence instead of reputation. Two kinds of "can't run this
one" are handled without aborting the batch, each recorded as its own
`md_status` so you can tell them apart at a glance: a requested model
whose package isn't installed is recorded `unavailable`; a reference
structure with no curated CIF (see below) is recorded
`missing_reference`. The command only exits non-zero if *nothing* in the
batch could actually be run.

**Current status: no experimental reference CIFs are bundled with this repo
yet.** `xtal/validation/references.py` defines the reference set (`mgo`,
`quartz`, `urea`, `naphthalene`, `calcite`, `mof5`, `cu_acac2`), but the
`--set smoke`/`--set full` entries need curated CIFs from the
Crystallography Open Database that haven't been added (see
`xtal/validation/data/README.md` for the curation procedure). Concretely:
running the command above **today** relaxes nothing and reports every row
as `missing_reference` with the missing filename in its message, and exits
non-zero — a readable status, not a crash. `--set test` runs today, against
a small built-in synthetic Cu cell; it exercises the harness itself, not a
real model-vs-experiment comparison. In short: this engine has the
machinery to be validated against experiment, but that comparison has not
actually been run yet — don't take "the validation harness exists" as "the
results have been checked against experimental data."

## Testing

```bash
pip install -e ".[dev]"
pytest -q
```

`pytest -q` (the default `addopts` in `pyproject.toml`) runs everything
except tests marked `slow`. As of this writing that is the *entire* current
suite — every test runs against EMT or synthetic/builtin structures, no
real MLIP needed. The `slow` marker is reserved for tier-3 tests that
exercise a real installed MLIP; none exist in this repo yet because no such
tests have been written, not because the marker is unused by convention.

## Tier-3 validation (manual, once a real MLIP is installed)

Not part of the automated test suite — this is the first actual *use* of
the tool once you have a real model and curated reference CIFs available:

```bash
pip install -e ".[mace]"
xtal validate --models mace-mp --set smoke --md-steps 20000
```

Target criteria (see the design spec): smoke-set relax within 3% of
experimental cells, a 20 ps NPT run with zero guard trips, mean cell
parameters within 3%; then a 3-point `thermal_expansion` run reproducing
the experimental sign of thermal expansion per axis, within a factor of 2
in magnitude. Compare at least one model with and without `d3` dispersion
before choosing a default.
