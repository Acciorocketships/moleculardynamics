# Crystal MD Engine — Design Spec (Sub-project 1)

**Date:** 2026-08-15
**Status:** Approved design, pre-implementation
**Package name:** `xtal` (working name)

## 1. Context

Personal research tool for simulating crystals — specifically **metal-containing
molecular crystals** (coordination compounds, metal-organic systems), with
inorganic and organic crystals as supporting cases. Reference product:
BIOVIA Materials Studio (Forcite + Polymorph + related modules).

The overall program is five sub-projects:

1. **This spec** — shared relax/MD engine, validated against known crystals
2. CSP — crystal structure prediction (search, cluster, rank)
3. Thermodynamics — free energies, polymorph ranking at temperature
4. Transport — MSD/diffusion, VDOS, conductivity
5. Analysis & visualization beyond validation needs

Everything downstream consumes this engine. Physics backends are **universal
machine-learned interatomic potentials (MLIPs)** — not classical forcefields,
which fail on metal coordination (fixed point charges cannot represent
polarization/charge transfer; benchmarks show top uMLIPs beating classical FFs
across all MOF modeling tasks).

## 2. Scope

### In scope

- Load/normalize/validate crystal structures (CIF, POSCAR, extxyz)
- Model registry: 4–5 swappable universal MLIPs behind one name→calculator seam
- `relax()` — variable-cell geometry optimization
- `md()` — NPT (fully flexible cell), NVT, NVE, with staged equilibration
- Trajectory + result objects with full provenance
- Physicality guards (MLIPs fail *silently*; guards are the correctness net)
- Analysis: time-averaged lattice parameters (with uncertainties), density,
  thermal expansion from a temperature series
- Validation harness: curated reference set + per-model scorecard
- Python API (notebook-first) + minimal CLI

### Out of scope (later sub-projects)

- CSP search, clustering, ranking
- MSD/diffusion/VDOS analysis (though `md()` output must support them: unwrapped
  positions, optional velocities, adequate sampling rates)
- Free-energy methods
- MLIP fine-tuning (registry design must not preclude it)
- Remote execution (a `Runner` protocol seam only; `LocalRunner` is the sole
  implementation)
- GUI/visualization (export to OVITO-readable formats only)
- Fixing broken input structures (missing H, disorder) — we *detect* and refuse,
  we do not repair

## 3. Architecture

Single lane: ASE `Atoms` as the structure object, ASE `Calculator` as the model
seam. No wrapper class around `Atoms` — normalization happens in `load()`,
invariants are re-checked at operation entry, provenance lives on results.

```
┌────────────────────────────────────────────────────────┐
│ operations   relax()   md()   thermal_expansion()      │ ← the tool
├────────────────────────────────────────────────────────┤
│ models       registry: name → (calculator, cutoff,     │
│              dispersion flag, version/hash)            │ ← pluggable seam
├────────────────────────────────────────────────────────┤
│ structure    load, normalize, validate, supercell      │
├────────────────────────────────────────────────────────┤
│ results      RunResult / RunFailure / Trajectory       │
│              provenance sidecar                        │
└────────────────────────────────────────────────────────┘
   guards/      cross-cutting physicality checks
   analysis/    lattice, expansion (block-averaged errors)
   validation/  reference set + scorecard harness
   runners      Runner protocol; LocalRunner
```

### Module layout

```
xtal/
  structure.py        load/save, cell normalization, validation, supercells
  models.py           MODELS registry, lazy imports, D3 composition
  relax.py            variable-cell relaxation
  dynamics.py         NVE/NVT/NPT with staged protocol
  results.py          RunResult, RunFailure, Trajectory, provenance
  guards.py           physicality checks + thresholds
  units.py            single home for unit conversions (user-facing ↔ ASE)
  analysis/
    lattice.py        time-averaged cell params + block-averaged uncertainties
    expansion.py      thermal expansion from T-series (weighted fit)
  validation/
    references.py     bundled reference structures + experimental values
    harness.py        models × structures → per-model JSON → merged scorecard
  runners.py          Runner protocol, LocalRunner
  cli.py              xtal relax | md | validate | info
```

### Key dependencies

Core: `ase >= 3.24`, `numpy`, `spglib`, `pymatgen` (CIF parsing with occupancy
reporting; StructureMatcher later). Each MLIP is an **optional extra**:
`xtal[mace]`, `xtal[orb]`, `xtal[mattersim]`, `xtal[chgnet]`, `xtal[fairchem]`,
plus `xtal[d3]` (torch D3 dispersion). MLIP packages pin conflicting torch
versions; one environment may not hold all models. The registry degrades
gracefully (absent package → model listed as unavailable), and the validation
harness writes per-model JSON so scorecards merge across environments.

## 4. Units and conventions

User-facing everywhere: **K, GPa, eV, Å, fs**. All conversion to/from ASE
internal units lives in `units.py` and nowhere else. Default pressure 0 GPa
(ambient ≈ 1e-4 GPa is indistinguishable for solids). ASE stress sign
convention documented at the one place it crosses the API (RunResult.stress,
in GPa).

Cells are normalized to **upper-triangular** form on load (required by
`ase.md.npt.NPT`); rotation is recorded in provenance. PBC is `[True]*3`
always — a crystal without PBC is a cluster.

## 5. Structure layer (`structure.py`)

`load(path, *, model=None, auto_supercell=True) -> Atoms`

1. Parse (pymatgen for CIF; ASE for POSCAR/extxyz), convert to `ase.Atoms`.
2. **Reject partial occupancy / disorder** with a clear error naming the sites.
   No silent rounding — there is no valid way to place half an atom.
3. **Missing-hydrogen heuristics**: organic C present but zero H → error;
   X–H bond lengths far outside covalent expectations → warning. We detect,
   we do not repair.
4. Normalize cell to upper-triangular; set PBC; wrap fractional coords into cell.
5. **Minimum-image check**: compute the three perpendicular widths of the cell
   (distance between opposite faces — NOT vector lengths; a skewed 12 Å vector
   can bound a 7 Å slab). If min width < 2 × model cutoff (+0.5 Å margin):
   auto-build the smallest sufficient supercell (loud log) or raise if
   `auto_supercell=False`. Requires `model=` to know the cutoff; without it the
   check runs at operation entry instead.
6. Detect and record space group (spglib, `symprec=1e-3`).

Also: `make_supercell(atoms, nx, ny, nz)`, `save(atoms, path)` (CIF, POSCAR,
extxyz).

## 6. Model registry (`models.py`)

```python
@dataclass(frozen=True)
class ModelSpec:
    name: str              # "mace-mp", "orb-v3", "mattersim", "chgnet", ...
    cutoff: float          # Å — feeds min-image checks
    dispersion: str        # "none" | "built-in"
    make: Callable[..., Calculator]   # lazy import inside

get_calculator(name, *, device="cpu", dtype="float64", d3=False) -> Calculator
available_models() -> list[str]      # only those whose package imports
```

- Initial registry: `mace-mp` (MACE-MP medium), `mace-mpa`, `orb-v3` (omat),
  `mattersim`, `chgnet`; `esen` (fairchem) optional — heavier install, gated
  weights.
- **Dispersion composition**: `d3=True` wraps the base calculator with a torch
  D3(BJ) term via `SumCalculator`. **Refuses** if `dispersion == "built-in"` —
  stacking D3 on a model trained with D3 double-counts. This matters:
  most uMLIPs are PBE-trained and PBE has essentially no vdW attraction, yet
  vdW *is* the cohesion of molecular crystals. Scorecard compares model vs
  model+D3 head-to-head.
- **Precision/device policy**: `float64` + CPU is the correctness baseline.
  `float32` on accelerators (MPS/CUDA) is allowed for throughput; the NVE
  drift check is the acceptance test for it. Device and dtype always recorded
  in provenance.
- Registry records package version + checkpoint identifier/hash for provenance.
- Energies are **not comparable across models** (different DFT references).
  Results are tagged with model name+version; documentation forbids
  cross-model ΔE. (Load-bearing rule for later CSP ranking.)

## 7. Operations

### 7.1 `relax()`

```python
relax(atoms_or_result, model, *,
      fmax=0.01,            # eV/Å, combined force+stress criterion
      steps=1000,
      cell=True,            # variable-cell via FrechetCellFilter
      fix_symmetry=False,   # ASE FixSymmetry constraint
      pressure=0.0,         # GPa, scalar external pressure
      d3=False, device="cpu", dtype="float64") -> RunResult | RunFailure
```

- `FrechetCellFilter` (better conditioned than UnitCellFilter) + FIRE.
- Space group detected before and after; **symmetry breaking is reported
  prominently** — it is either genuine instability or model pathology, and
  both deserve eyes.
- Guards active each step (volume, contact, force, energy — §9).
- `converged: bool` is honest: hitting `steps` without meeting `fmax` returns
  `converged=False`, never a silent success.
- Accepts `Atoms` or a prior `RunResult` (chaining).

### 7.2 `md()`

```python
md(atoms_or_result, model, *,
   ensemble="NPT",          # "NPT" | "NVT" | "NVE"
   T=300.0,                 # K
   P=0.0,                   # GPa (NPT)
   steps=50_000,
   timestep=1.0,            # fs
   warmup_steps=5_000,      # NVT Langevin thermalization before production
   sample_interval=100,     # steps between saved configurations
   save_velocities=True,    # at sampled frames
   seed=None,               # recorded in provenance; None → random, recorded
   run_dir=None,            # default runs/<name>-<timestamp>/
   max_walltime=None,       # seconds; graceful stop, partial traj valid
   guards=None,             # override thresholds / disable individually
   d3=False, device="cpu", dtype="float64") -> Trajectory | RunFailure
```

**Staged protocol (default, skippable):**

1. Velocities: Maxwell–Boltzmann at T, then `Stationary()` — COM momentum
   zeroed. **No** angular-momentum zeroing: under PBC rigid rotation is not a
   free mode; `ZeroRotation` would be wrong.
2. Warmup: Langevin NVT (`friction=0.01 fs⁻¹`, `fixcm=True`), `warmup_steps`.
   Warmup frames are logged but flagged; analysis excludes them by default.
3. Production:
   - **NPT**: `ase.md.npt.NPT` (Nosé–Hoover + Parrinello–Rahman, fully
     flexible cell). Defaults: `ttime=25 fs`; `pfactor = ptime² · B₀` with
     `ptime=100 fs`, `B₀=30 GPa` (soft-crystal guess; override for stiff
     materials).
   - **NVT**: Langevin (robust default).
   - **NVE**: velocity Verlet — needed for the conservation test, and the
     right production ensemble for transport work later (thermostats distort
     dynamics).

**Timestep**: default 1.0 fs. H atoms vibrate with ~11 fs periods; no
constraint algorithms exist for MLIPs (bonds are not explicit), so the
timestep carries the full burden. Warn suggesting 0.5 fs when H present and
T > 600 K.

**Two logging streams, independent rates:**

- *Scalars, every step, crash-safe*: E_pot, E_kin, T, all six cell params,
  volume, stress trace (pressure), COM speed. Appended to `scalars.csv`,
  buffered ~1000 steps, flushed on guard trip and shutdown.
- *Configurations, every `sample_interval` steps*: positions (and velocities
  if `save_velocities`) appended to `frames.traj` (ASE format — streams
  incrementally; a crash loses nothing already written; doubles as restart
  point).

**Positions are stored unwrapped** (ASE dynamics do not wrap; we assert this
and never wrap post hoc). Wrapping corrupts MSD with cell-length jumps —
the classic silent transport bug. Analysis assumes unwrapped input.

Sampling guidance (documented, since a sparse trajectory cannot be densified):
structure/lattice work 100–1000; future MSD 10–100; future VDOS needs
velocities every 1–5 steps (Nyquist for ~3000 cm⁻¹ C–H stretches ⇒ < ~5 fs
sampling).

**Restart**: warm restart from the last saved frame with a fresh thermostat.
Nosé–Hoover extended variables are not serialized — a true bit-exact restart
is out of scope; the discontinuity is documented, not hidden.

### 7.3 `thermal_expansion()`

```python
thermal_expansion(atoms_or_result, model,
                  temperatures=(100, 200, 300, 400, 500),
                  **md_kwargs) -> ExpansionResult
```

Relax once, then chain: each temperature starts from the previous
temperature's final frame (cuts equilibration substantially). Per-T mean cell
parameters with block-averaged uncertainties; α per axis + volumetric from a
**weighted** linear fit. Result carries every per-T Trajectory reference.
If any temperature point returns `RunFailure`, remaining points are skipped
and the partial `ExpansionResult` carries the failure — completed points stay
analyzable, and the fit is only attempted with ≥3 valid points.

## 8. Results and provenance (`results.py`)

**`RunResult`** (relax): final `Atoms`, energy (eV), forces, stress (GPa),
`converged`, steps taken, spacegroup before/after, provenance.

**`Trajectory`** (md): lazy view over `frames.traj` + `scalars.csv` on disk —
frames never fully loaded into RAM. Methods: `lattice_parameters()`,
`volume()`, `density()`, `energy()`, `temperature()` — each returns
(mean, uncertainty) with `equilibration` fraction discarded (default 0.2,
warmup always excluded, both recorded); `frames()` iterator;
`export(path)` → extxyz for OVITO; `.provenance`.

**`RunFailure`**: guard name, offending frame (saved), step index, scalars up
to failure, provenance. Failures are data — returned, not raised, from guard
trips. (Programming errors still raise normally.)

**Provenance** — JSON sidecar written at run start, finalized at end:
input structure hash + source path; model name/version/checkpoint hash;
dispersion on/off; every call parameter incl. seed, device, dtype; cell
normalization rotation; package versions (xtal, ase, numpy, torch, model pkg);
python version; hostname/platform; timestamps; xtal git commit; outcome.

**Run directory layout** (pinned so analysis can always find inputs):

```
runs/<name>-<timestamp>/
  provenance.json
  input.extxyz          # exact post-load structure
  scalars.csv
  frames.traj
  events.log            # stage transitions, warnings, guard reports
  result.json           # summary or failure record
```

## 9. Guards (`guards.py`)

MLIPs fail by returning **plausible garbage**, not by raising. Guards are the
primary correctness mechanism. Checked every step (cheap scalars) or every
sampled frame (geometry). All thresholds overridable per-run; each guard can
be set to `fail` (default) or `warn`.

| Guard | Default trip condition | Catches |
|---|---|---|
| Volume drift | \|V/V₀ − 1\| > 25% (V₀ = post-warmup) | cell collapse/explosion — the canonical uMLIP instability |
| Close contact | any pair < 0.7 × Σ covalent radii | overlapping atoms; the frame before a blowup |
| Energy sanity | NaN/inf anywhere; per-step \|ΔE\| > 0.05 eV/atom in production | numerical failure |
| Force magnitude | max \|F\| > 50 eV/Å | runaway dynamics |
| COM drift | \|v_COM\| > 10 × √(k_B·T/M_total) after zeroing | flying-ice-cube; corrupted future MSD |
| Min-image width | min perpendicular width < 2×cutoff + 0.5 Å | self-interaction (checked at load AND during NPT — cells shear) |
| Cell skew | any cell angle < 40° or > 140° | drift toward degenerate lattice (warn-only default) |
| Metal coordination | ligand (metal↔non-metal only, NOT metal–metal) coordination number of any metal center changes vs post-relax reference (neighbors within 1.25 × Σ covalent radii), sustained for `coordination_persistence` (default 2) consecutive checks | mishandled metal–ligand bonding — the documented uMLIP weak spot on organic linkers; the guard for *this project's* chemistry. Metal–metal contacts are excluded and persistence is required specifically so ordinary thermal flicker in close-packed metals (bulk fcc Cu, Cu paddlewheels, Zr₆ oxo SBUs) doesn't false-trip; a pure-metal system has no ligands at all and is structurally inert to this guard (Task 15) |

On trip: stop, flush scalars, save offending frame, return `RunFailure`.
Principle: never return a number we cannot defend.

## 10. Analysis (`analysis/`)

- All time averages exclude warmup + equilibration fraction (recorded).
- **Block averaging** for every reported uncertainty — MD frames are
  correlated; naive σ/√N lies. Block size doubled until the error estimate
  plateaus.
- COM position subtracted per-frame in any displacement-based analysis
  (belt-and-braces alongside the COM guard).
- `expansion.py`: weighted least squares of cell params vs T; reports α_a,
  α_b, α_c, α_V with fit uncertainties; flags non-linearity (residual check)
  rather than forcing a line through a phase transition.

## 11. Validation (`validation/`)

A thin harness over the same public API (no private paths — validation
exercises exactly what users call).

**Reference set** — criteria: experimentally well-characterized 300 K
structures; ordered (no disorder); small cells; span the chemistry axes
(ionic / covalent / H-bonded organic / vdW organic / metal-organic framework /
molecular coordination compound); **sourced from Crystallography Open Database
or regenerated from published lattice parameters** (CSD entries cannot be
redistributed). Candidates meeting the criteria, final COD IDs pinned in
`references.py` at implementation:

| Structure | Axis | Note |
|---|---|---|
| MgO (periclase) | ionic baseline | trivial; if this fails, stop |
| α-quartz SiO₂ | covalent network | anisotropic expansion, classic data |
| Urea | H-bonded organic | small, superbly characterized |
| Naphthalene | vdW organic | the D3 sensitivity showcase |
| Calcite CaCO₃ | ionic-molecular | negative α along a — sign test |
| MOF-5 (IRMOF-1) | metal-organic framework | negative thermal expansion |
| Cu(acac)₂ | molecular coordination compound | ordered; closest to target chemistry |

Smoke subset: MgO, urea, Cu(acac)₂.

**Per structure × model (× ±D3)**: relax → cell params vs experiment;
20 ps NPT at 300 K → stability (guard trips?), mean params vs experiment.
Full tier adds a 3-point thermal expansion on quartz + urea vs published α.

**Output**: one JSON per (model, structure) → merged Markdown/CSV scorecard.
JSONs merge across environments (the dependency-conflict escape hatch).

## 12. Runners (`runners.py`)

`Runner` protocol: `submit(job) -> handle`, `status(handle)`,
`result(handle)`. `LocalRunner` executes in-process, blocking, with progress
logging. Nothing else implemented now; SLURM/cloud implement the same
protocol later without touching operations. This seam is deliberately boring.

## 13. CLI (`cli.py`)

```
xtal info                         # available models, versions, devices
xtal relax  STRUCT --model M [--d3] [--fix-symmetry]
xtal md     STRUCT --model M --ensemble NPT --T 300 --P 0 --steps 50000
xtal validate --models M1,M2 --set smoke|full --out DIR
xtal scorecard DIR/*.json         # merge → scorecard.md
```

Thin argparse wrappers over the Python API. Nothing exists in the CLI that
does not exist in the API.

## 14. Testing

**Tier 1 — unit (fast, always).** Cell normalization round-trips (incl.
rotation bookkeeping); perpendicular-width computation vs hand-computed
triclinic cases; CIF rejection paths (occupancy, missing H); guard logic on
synthetic inputs; provenance completeness; units round-trips; block-averaging
against synthetic correlated series with known answers.

**Tier 2 — integration (fast, always; mock physics).** Full pipeline
relax → md → analysis with ASE's `EMT` (Cu) and Lennard-Jones: runs in
seconds, no downloads. Invariants:

- Relaxing a relaxed structure is a no-op (idempotence)
- `fix_symmetry=True` preserves the space group
- **NVE energy drift < 1 meV/atom over 10 ps** (EMT, 1 fs) — the integrator
  acceptance test, and the precision policy's acceptance test on real models
- Stress on a relaxed structure ≈ 0 within `fmax`-consistent tolerance
- Deliberately corrupted structures trip the *specific* expected guard
- Synthetic trajectory with prescribed linear COM drift → analysis recovers
  and removes exactly that drift
- Warm restart continues within tolerance of an unbroken run (statistical,
  not bit-exact)

**Tier 3 — validation (slow, on demand, never CI).** The §11 harness with
real MLIPs. Run when physics code changes or a new model lands.

## 15. Success criteria

1. Tiers 1–2 pass on a clean machine with core deps only.
2. With ≥2 real MLIPs installed: smoke set relaxes with every cell parameter
   within 3% of experiment; 20 ps NPT at 300 K completes with zero guard
   trips; time-averaged params within 3%.
3. Thermal expansion on quartz or urea reproduces the experimental **sign**
   per axis and magnitude within a factor of 2 for at least one model config.
4. Scorecard produced comparing ≥3 model configs (incl. one ±D3 pair), merged
   from ≥2 environments if dependency conflicts force the split.
5. A `RunFailure` from a deliberately over-strained MOF names the guard, the
   frame, and reproduces from provenance alone.

## 16. Known limitations (accepted, documented)

- **Charge/oxidation-state blindness**: MLIPs infer from geometry only;
  Fe²⁺/Fe³⁺ ambiguity is real. Mitigation is fine-tuning (out of scope).
- **No long-range electrostatics**: interactions learned within ~5–6 Å;
  screening is implicit in training data.
- **Silent extrapolation**: no per-prediction uncertainty; guards + validation
  are the only net.
- **Organic linkers are the weak spot** of inorganic-trained uMLIPs
  (MOFSimBench finding) — exactly why the coordination guard and the
  validation-first posture exist.
- **Restart discontinuity**: thermostat state not serialized.
- **Performance envelope**: ~200-atom cell, float64 CPU on Apple Silicon:
  O(1–5) steps/s → 20 ps validation runs are hours; nanosecond production is
  not laptop work (the Runner seam is the path).
- **Polymorph-ranking resolution**: uMLIP energy errors (~20–33 meV/atom on
  MOF-like systems) are coarse against <2 kJ/mol (~0.5–1 meV/atom) polymorph
  gaps. Relative errors between packings of one molecule cancel substantially,
  but final CSP ranking will need fine-tuned or DFT re-scoring (sub-project 3).

## 17. Future seams (designed-for, not built)

- New MLIP → one `ModelSpec` entry.
- Fine-tuned checkpoints → registry accepts local checkpoint paths.
- SLURM/cloud → `Runner` implementations.
- CSP (sub-2) consumes `relax()` in bulk; flexible-cell NPT and the
  min-image/coordination guards were shaped for that load.
- Transport (sub-4) consumes `md()` trajectories — unwrapped positions,
  optional per-frame velocities, NVE production support already in place.
