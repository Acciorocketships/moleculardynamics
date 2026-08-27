# Known issues

Findings raised during development and deliberately deferred. Every one was
verified by measurement, not speculation. Nothing here blocks ordinary use of
the Python API; read §1 before quoting any number from this tool.

Last updated 2026-08-27, after four models, four structures, and a defect sweep.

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
curated and tested. orb-v3 is best or tied-best on
every structure, fastest overall (2.9 min for all three vs 29-33 for mace-mp
and chgnet), converges everywhere, and gave the best Cu(acac)2 NPT result --
recommended default, with mattersim as a near-equivalent cross-check. Running
two independently trained models and checking they agree is the cheapest guard
against a confidently wrong answer when no experimental reference exists, which
is the CSP situation by definition. `quartz`, `naphthalene`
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

Ten items from this list were fixed on 2026-08-27 after real MLIP use exposed
them (orb-v3's broken factory, scalar buffering, the cell-shape guard, the
chelate false positive, guard-mode validation, `relax()` warnings, the JSON
null bug, the empty-trajectory crash, the `lattice.py` docstring, and two test
hygiene issues). What remains:

| Area | Issue |
|---|---|
| `dynamics.py` | `md()` re-wraps positions at entry, so a chained restart loses unwrapping across the seam. Matters for cross-segment MSD — which sub-project 4 (transport) is specified to consume, and which `thermal_expansion` already exercises by chaining temperature points. The highest-value remaining item. |
| `validation/harness.py` | A model badly wrong in volume trips `volume_drift` during relax, so the harness records `failed` rather than quantifying how wrong. The worst models are the ones you most want a number for. |
| `dynamics.py` | An entry-check `RunFailure` has `run_dir=None` while the README says a run directory is always created. |
| `dynamics.py` | A walltime stop during warmup returns `(nan, nan)` while `summary` says `completed`. (The related `n_frames == 0` crash in `last_atoms()` is fixed — it now raises a readable error.) |
| `structure.py` | `ensure_min_image` returns the input object when the cell is already large enough but a fresh object otherwise — aliasing inconsistency for direct callers. |
| `guards.py` | `_ref_coord` is keyed by index into the reference structure and compared against indices in the current one; unreachable at fixed composition, but the `current is None` branch exists precisely because composition can change. |
| `models.py` | `verify_model()` and `xtal info --verify` now catch a broken factory, but nothing runs them automatically — a CI job or a periodic check would have caught orb-v3's dead factory years earlier. |
| `dynamics.py` | `_npt_user_view` recomputes energy/forces/stress each logged step, relying on the calculator's result cache. Now measurable with real MLIPs installed — worth timing before a long production run. |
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
