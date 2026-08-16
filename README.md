# xtal

Crystal MD engine: ASE + swappable universal MLIPs. Flexible-cell NPT,
physicality guards, full provenance, validation scorecards.

`xtal` runs geometry relaxation and molecular dynamics on crystal structures
against any machine-learned interatomic potential (MLIP) that exposes an ASE
`Calculator`, plus the built-in EMT potential for fast, dependency-free
smoke testing. Both `relax()` and `md()` are checked against a set of
physicality guards (volume drift, close contacts, coordination changes,
minimum-image violations, runaway forces, ...) so a model that fails by
returning plausible-looking garbage — the normal MLIP failure mode — is
caught rather than silently reported as a result.

One guard is scoped: the per-step energy-jump check (|ΔE| > 0.05 eV/atom)
runs in `md()` production only. It is not armed during `md()` warmup
(Langevin kicks are not the conservative fixed-timestep dynamics the
threshold describes) or during `relax()` (an optimizer's energy changes
monotonically and by design — measured on 108-atom EMT Cu, an ordinary
+10% strained start exceeds the threshold on 2 of 9 guard checks, so
arming it would reject correct relaxations). The NaN/inf half of that
guard is always armed. Every threshold and every guard's fail/warn/off
mode is overridable per run via `guard_config=`, and the effective
configuration is recorded in provenance.

Neither operation ever resizes your structure. If a cell is too small for
the model's interaction cutoff, both return a `RunFailure` naming the
`min_image` guard rather than silently building a supercell — energy is
extensive, so a silent supercell would silently change every extensive
quantity in the result. Supercell explicitly instead:
`load(path, cutoff=...)` or `make_supercell(atoms, reps)` — both are
importable straight from `xtal` (`from xtal import load, make_supercell`),
same as everything else in this section.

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

s = load("my_compound.cif", cutoff=5.0)
opt = relax(s, "emt")                           # variable-cell
print(opt.cell_parameters, opt.spacegroup_after)

traj = md(opt, "emt", ensemble="NPT", T=300, steps=50_000, seed=1)
print(traj.lattice_parameters())                # (mean, err) per parameter

exp = thermal_expansion(s, "emt", temperatures=(100, 200, 300, 400))
print(exp.alphas)
```

**On the model name.** The example above uses `"emt"` because EMT is the
only model this code has ever actually been run against. `xtal` registers
four MLIP factories — `mace-mp`, `chgnet`, `orb-v3`, `mattersim` — and
swapping the name is all the API asks of you, but **none of those four
code paths has ever been executed**: no MLIP package is installed in the
environment this was developed and tested in, so every one of them is an
untested import-and-construct path. Expect to debug the factory the first
time you use one. EMT, by contrast, is elemental-metal-only (it has no
parameters for O, N, C, ...), so it is a smoke-test potential, not a
research one. This is a real gap between what the registry advertises and
what has been demonstrated.

Failures return `RunFailure` (guard name, step, saved frame) — never a
plausible wrong number.

**Where provenance lands.** `md()` creates `runs/<name>-<timestamp>/` and
writes `provenance.json` (code versions, git commit, structure hash, seed,
device/dtype, every call parameter including the effective guard
configuration) alongside `input.extxyz`, `scalars.csv`, `frames.traj`,
`events.log` and `result.json`. **`relax()` writes nothing to disk** — it
has no trajectory or scalar stream to stream, and is meant to be callable
in bulk. Its provenance is returned in memory on the result:
`result.provenance.to_dict()`, or `result.provenance.write(path)` to
persist it yourself.

## Units and conventions

User-facing units are **K, GPa, eV, Å, fs** everywhere; all conversion to
and from ASE's internal units lives in `xtal/units.py` and nowhere else.

- `RunResult.stress_gpa` is Voigt-ordered `[xx, yy, zz, yz, xz, xy]` in GPa
  and follows **ASE's sign convention: positive means tension.** It is
  σ = (1/V) ∂E/∂ε, so a cell held under 5 GPa of pressure reports
  `stress_gpa[:3] ≈ -5`, not `+5`. Hydrostatic pressure is minus the mean
  of the first three components — which is why the `press_GPa` column in
  `scalars.csv` (already flipped, positive = compression) has the opposite
  sign to `stress_gpa`.
- `scalars.csv`'s `com_speed` column is `|Σp| / M_total` in **ASE's native
  units** — Å per ASE time unit, where 1 ASE time unit = 10.1805 fs.
  Multiply by `xtal.units.FS` (≈ 0.0982) for Å/fs. It is deliberately not
  converted: the `com_drift` guard threshold is built in the same native
  system.
- Cells are normalized to a standard orientation on load, and PBC is always
  `[True]*3`.

## CLI

The same operations are available from the shell; `xtal <cmd> --help` shows
full options. The CLI is a thin wrapper — every flag maps directly to a
Python API parameter, with the same default, with one deliberate exception:
`xtal relax`/`xtal md` load with `auto_supercell=False` regardless of
`load()`'s own default, so an undersized cell gets the identical clean
`min_image` refusal `relax()`/`md()` themselves give, rather than a silent
resize happening one call earlier, before either function ever sees the
structure. Pass `--supercell` to opt back into the old auto-resize
convenience; when it actually builds one, the CLI prints what it built
(the repetition and the resulting atom count), not just the underlying
`UserWarning`.

```bash
xtal info                                          # registered models + availability
xtal relax structure.cif --model emt
xtal md structure.cif --model emt --ensemble NVT --T 300 --steps 5000
xtal relax structure.cif --model emt --supercell   # auto-supercell instead of refusing
xtal validate --models emt,mace-mp --set test       # --set smoke/full need curated CIFs, see below
xtal scorecard scorecard/*.json                    # re-merge JSONs into one table
```

A guard trip — including the `min_image` refusal on an undersized cell —
prints a short message (`FAILED guard=... step=... : ...`) and exits
non-zero — never a traceback.

## Validate before trusting

```bash
xtal validate --models mace-mp,chgnet --set smoke
```

This relaxes and runs 300 K NPT on each reference structure in the chosen
set, compares the resulting cell parameters against the deposited
experimental cell, and writes one JSON per (model, structure) plus a merged
Markdown scorecard — so before picking a model for real work you can check
it against evidence instead of reputation. Each row carries the length
error (%, supercell-corrected — references are compared against the
deposited *single* cell however large a supercell the model's cutoff
forced), the angle deviation (absolute degrees), and an explicit PASS/FAIL
against that entry's own tolerances. The MD is seeded by default, and each
row records its `seed` and `run_dir` so it can be traced back to the
provenance record of the run that produced it. Two kinds of "can't run this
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

## Known limitation: thermal-expansion uncertainties are understated

`thermal_expansion()` returns α per axis and volumetric α with fit
uncertainties. **Those uncertainties are too small, by roughly a factor of
3. Do not quote them as-is.**

For a cubic crystal α_a = α_b = α_c exactly, by symmetry. Three of four
test runs violated that at reduced chi-squared ≈ 9–13 — the three fitted
values disagree with each other far beyond their stated error bars, which
for quantities that are equal by construction can only mean the error bars
are too small (by about √(9–13) ≈ 3×). It does not come from
`block_average`, which is well calibrated per run; the most likely source
is that `thermal_expansion` chains each temperature from the previous
one's final frame (spec-mandated, and it does cut equilibration cost),
which makes the per-temperature means serially correlated while
`fit_alpha`'s weighted least squares assumes they are independent.
Diagnosing and fixing that properly is its own piece of work and has not
been done. The `nonlinear` flags (chi² > 4) are affected the same way and
will over-report non-linearity.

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
