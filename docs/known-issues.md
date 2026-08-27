# Known issues

Findings raised during development and deliberately deferred. Every one was
verified by measurement, not speculation. Nothing here blocks ordinary use of
the Python API; read §1 before quoting any number from this tool.

Last updated 2026-08-26, after the first tier-3 validation with a real MLIP.

## 1. Read this before trusting a number

**MACE-MP alone cannot hold a molecular crystal at temperature.** Verified
2026-08-26: urea and Cu(acac)2 both come apart under NPT, expanding ~25% in
volume along the van der Waals direction until the volume guard stops them.
**D3 dispersion is necessary but not sufficient**: it rescues urea (2.9% max
error) but not Cu(acac)2, which completed with NO guard trip while landing
+11.5% on b and -5.6 deg on beta. Pass `d3=True` for molecular or metal-organic
work -- it is not optional -- but do not treat a completed run as a correct one.
See `docs/validation-2026-08.md`.

**A completed run is not a correct run.** Cu(acac)2 + D3 finished all 800
production steps with every guard silent and produced a cell 11.5% wrong. The
guards catch structures coming apart; they do not check whether the answer is
right. Compare against a reference, or treat the number as unvalidated.

**A 0 K relaxation tells you nothing about finite-temperature stability.**
Every relaxation matched experiment to under 1%, including both structures
that then disintegrated. urea relaxed to 0.42% and came apart 0.4 ps later.
Never treat a good relaxation as validation.

**The failure boundary is van der Waals cohesion, not metal-organic
chemistry.** MOF-5 (3D framework, bonded in every direction) passes at +0.32%
with orb-v3+D3 at 280 K. Cu(acac)2 (discrete molecules stacked by dispersion)
fails at 7-11.5% with every model tested. MOF frameworks are within reach;
molecular coordination crystals are not. This constrains sub-project 2 -- CSP
on molecular crystals depends on exactly the packing energies these models get
wrong.

**Validation coverage is four models and four structures.** `mace-mp`, `orb-v3`,
`mattersim` and `chgnet` have all been run; MgO, urea, Cu(acac)2 and MOF-5 are
curated and tested. orb-v3 is both the most accurate and the fastest (16x
chgnet on Cu(acac)2) and is the recommended default. `quartz`, `naphthalene`
and `calcite` remain uncurated. **Thermal expansion has still never been run
with a real MLIP** -- COD 1516287-1516294 is a 120-500 K MOF-5 series whose
NEGATIVE expansion is a sign test, and it is the strongest remaining
unperformed check.

**Runs to date are short** — 800 production steps ≈ 0.8 ps. Enough to tell a
crystal that holds from one that does not; not enough for converged
finite-temperature averages.

**All five models coexist in one environment.** `mace-torch` pins
`e3nn==0.4.4` and `mattersim` declares `e3nn>=0.5.0`, which pip calls
unsatisfiable -- but measured 2026-08-27, with e3nn 0.4.4 pinned all five
factories construct and mattersim reproduces its own MgO result bit-for-bit
(4.211 A, 0.024%). Its declared floor is conservative rather than enforced on
the paths this engine uses. Caveat: that is verification on one structure, not
proof mattersim is correct under 0.4.4 everywhere. If you see anything odd from
mattersim, check e3nn first. Run `xtal info --verify` after any dependency
change -- installing the other models once silently upgraded torch 2.11 -> 2.13
and left MACE unable to load its own checkpoint, while `available_models()`
still reported it available.

**Apple GPU (MPS) does not work** with `mace-torch` 0.3.16: its checkpoint
holds float64 tensors and it loads directly to the target device. Upstream
issue. Use CPU; float32 is 1.75x faster than float64 with indistinguishable
NVE energy conservation (measured).

**Thermal expansion α uncertainties are understated by roughly 3×.** For a cubic
crystal α_a = α_b = α_c exactly by symmetry; three of four test runs violated
that at χ²_red ≈ 9–13. `block_average` is well calibrated per-run (measured
scatter/reported = 1.10× over 8 independent NPT runs), so the understatement
enters at the fit stage — most likely because `thermal_expansion` chains each
temperature from the previous one's final frame, making the per-temperature
means serially correlated while `fit_alpha`'s weighted least squares assumes
independence. Inflate the quoted α errors, or run each temperature
independently from the same relaxed structure.

**Reported temperature reads ~1/N low** (0.9% at 108 atoms) because the degrees
of freedom count doesn't subtract the constrained centre of mass. Don't read a
small thermostat offset as a problem.

**`± nan` means "fewer than 8 production samples", not "zero uncertainty".**

**Energies are not comparable across models.** Different MLIPs have different
absolute references. Nothing in the code enforces this.

## 2. Deferred — worth doing before heavy use

| Area | Issue |
|---|---|
| `analysis/lattice.py` | Docstring claims the plateau branch protects lengths 32–63; it is structurally unreachable there (only one level clears the 32-block floor), so the conservative fallback always runs. The number is fine — mean 1.09×, max 1.60× on white noise — but the stated mechanism is wrong. |
| `relax.py` | Silently discards `engine.warnings`. Wiring `check_scalars` in made the warn-only `skew` guard reachable, but `relax()` has no run directory and `RunResult` has no warnings field, so a skewed cell produces no signal at all. |
| `validation/harness.py` | `_cell_err_pct` reports angle deviation now, but a model 40% off in volume trips `volume_drift` during relax and the harness stops quantifying it — the worst models score as `failed` rather than "wrong by X%". |
| `validation/harness.py:209` | Stores the string `"None"` rather than JSON `null` for a `RunFailure` without a run directory. |
| `dynamics.py` | `md()` re-wraps positions at entry, so a chained restart loses unwrapping across the seam. Matters for cross-segment MSD — which sub-project 4 (transport) is specified to consume. |
| `dynamics.py` | An entry-check `RunFailure` has `run_dir=None` while the README says a run directory is always created. |
| `dynamics.py` | A walltime stop before the first sampled frame gives `n_frames == 0`; `last_atoms()` then raises `IndexError` and `density()`/`export()` fail. A walltime stop during warmup returns `(nan, nan)` while `summary` says `completed`. |
| `dynamics.py` | Scalars are buffered at `flush_every=1000` rows, so a 1000-step run writes nothing to `scalars.csv` until it ends. With EMT that is seconds; with an MLIP at ~7 s/step it is two hours of no progress visibility, and `frames.traj` (which flushes per write) is the only way to watch a run. The buffer should scale with step cost or flush on a time interval, not a row count. |
| `guards.py` | **No guard watches cell *shape* at constant volume.** `volume_drift` checks V/V0 and `skew` checks angles, but a cell where one axis grows while another shrinks to compensate passes both. Observed live 2026-08-26: Cu(acac)2 + D3 at 190 K held V/V0 within 0.3% while the b-axis climbed monotonically 4.690 -> 4.928 A (+5.1% over experiment) with no guard reaction. A cell-shape guard on axis-length ratios versus the reference would catch it; the volumetric check structurally cannot. |
| `guards.py` | **The coordination guard false-positives on chelating ligands.** It counts every metal-nonmetal contact within `1.25*(r_i + r_j)`, but covalent radii make the Cu-C threshold (2.600 A) *wider* than Cu-O (2.475 A), even though a real Cu-C bond is no longer than Cu-O. Chelate ring carbons are geometrically forced ~2.75-2.85 A from the metal, so they sit just outside a threshold they can cross on thermal fluctuation. Observed 2026-08-26: mattersim+D3 on Cu(acac)2 tripped `coordination 4 -> 5` at step 300 on a ring **carbon at 2.576 A** -- 0.024 A inside the cutoff -- while all four donor oxygens were unchanged at 1.88-1.99 A. The metal was still square-planar 4-coordinate in every chemical sense. This affects most coordination chemistry: acac, en, EDTA, porphyrins, and MOF carboxylates are all chelates. Fix options: element-aware cutoffs rather than a single multiplicative factor; restricting the count to plausible donor elements (but organometallics have genuine M-C bonds); or a tighter factor for carbon specifically. Note the error is in the SAFE direction -- it stopped a run rather than passing a wrong number. |
| `structure.py` | `ensure_min_image` returns the input object when the cell is already large enough but a fresh object otherwise — aliasing inconsistency for direct callers. |
| `guards.py` | `_mode` treats any unrecognised mode string as `fail`. Fails safe, but silently ignores the caller's intent. |
| `guards.py` | `_ref_coord` is keyed by index into the reference structure and compared against indices in the current one; unreachable at fixed composition, but the `current is None` branch exists precisely because composition can change. |
| `models.py` | No test validates the `requires`/`distribution` strings against real package names. All five are correct today; a future typo would go undetected. |
| tests | `tests/test_models.py` registers three fake models into the global `MODELS` dict without teardown, leaking them for the rest of the session. Survives only on alphabetical file ordering. |
| tests | Harness tests create `runs/` directories in the working directory rather than a tmp path. |
| `dynamics.py` | `_npt_user_view` recomputes energy/forces/stress each logged step, relying on the calculator's result cache. Free with EMT; measure before the first real MLIP run — a cache miss would be a 2–4× slowdown on runs already expected to take hours. |
| `ase.md.npt.NPT` | Deprecated upstream; emits a `FutureWarning` on every NPT run, which is the default ensemble. |

## 3. Accepted limitations

- **The coordination guard is inert on pure-metal systems.** It counts only
  metal↔non-metal neighbours, because counting metal–metal contacts made it fire
  on ~64% of ordinary thermal steps in close-packed metals and reported cuprite
  copper as 14-coordinate instead of 2. Real structural destruction in an
  all-metal system is still caught by `close_contact`. Documented in
  `guards.py`.
- **The cell-shape guard assumes a run starts near equilibrium.** It measures
  deviation from the post-warmup cell, so a structure fed to `md()` while still
  far from its equilibrium cell will legitimately change shape and trip it.
  Observed in the project's own test suite: a deliberately strained triclinic
  fixture (14.4/15.1/15.8 Å at 87/94/97°) relaxed c by 5.0% under NPT and the
  guard fired correctly. Relax before running MD -- the documented workflow --
  or loosen `cell_shape` for a deliberately-strained start.
- **Symmetry loss after relaxing a large framework is usually tolerance, not
  physics.** `spacegroup_of` uses `symprec=1e-3`, which is tight for a big
  unconverged structure. Measured 2026-08-27: MOF-5 (424 atoms) relaxed with
  orb-v3+D3 reported `Fm-3m (225) -> P1 (1)`, but the cell stayed cubic to five
  decimals and atoms had drifted only 0.265 A max (0.092 A mean) off their
  Wyckoff positions -- at `symprec=0.05` it is still Fm-3m. Before concluding
  the structure changed, re-check at a looser symprec, and consider
  `relax(..., fix_symmetry=True)` for framework materials.
- **`relax()` writes nothing to disk** — no run directory, no `provenance.json`.
  It returns a `Provenance` object you can inspect or `.write(path)` yourself.
- **The energy-jump guard is unarmed during relaxation.** An optimiser's energy
  changes monotonically by design; measured false trips on ordinary starts
  (+10% strain exceeded 0.05 eV/atom on 2 of 9 checks). The NaN/inf half stays
  armed everywhere.
- **`relax()` refuses an input whose cell is more than ~33% off in volume**
  (the 0.25 `volume_drift` threshold, measured against the input cell). Correct
  for experimental structures; CSP candidates generated far from equilibrium
  will need a loosened `guard_config`.
- **`com_speed` in `scalars.csv` is in ASE-native velocity units**, not Å/fs —
  the one column not in the project's user-facing unit system. It matches the
  guard threshold it is compared against, which is the constraint that matters.
