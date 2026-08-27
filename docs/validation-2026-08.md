# Tier-3 validation: first real physics

Date: 2026-08-25/26. Machine: Apple M1 Pro, 16 GB, CPU only.
Model: **MACE-MP-0** (`mace-torch` 0.3.16, checkpoint `medium`, 42 MB).
Package: `xtal` at commit `6a526a5`, 197 tests passing.

This records the first time a machine-learned interatomic potential was run
through this engine. Everything before it used ASE's analytic EMT calculator
or synthetic data.

## Headline

| Structure | Type | Relax vs experiment | NPT at its measured T |
|---|---|---|---|
| MgO | ionic | +0.99% | **+1.48% — passed** |
| urea | H-bonded molecular | 0.42% | **failed** — volume_drift, +25% |
| Cu(acac)₂ | metal-organic | 0.40% | **failed** — volume_drift, +25% |
| urea **+ D3** | H-bonded molecular | 0.51% | **+1.8% / −2.9% — passed** |
| Cu(acac)₂ **+ D3** | metal-organic | 0.017% | **+11.5% b, −5.6° β — WRONG, no guard fired** |

**MACE-MP alone cannot hold a molecular crystal at temperature. D3 dispersion
is necessary but NOT sufficient.** It rescues urea; it does not rescue
Cu(acac)₂, where it fixes the volumetric collapse while leaving the packing
badly distorted.

**The Cu(acac)₂ + D3 run is the most important result here.** It completed with
no guard trip, tidy error bars and a full provenance record — and b is 11.5%
off, β 5.6° off. Volume moved only +5.1% (under the 25% threshold), β = 86.7°
sits inside the skew window, and Cu kept its ligands so the coordination guard
stayed silent. The molecules are intact; the crystal packing is wrong. Every
physicality check passed on a badly wrong answer.

Only the scorecard's `tolerance_pct` check caught it — and that requires an
experimental reference. Running `md()` on a novel structure, which is the point
of the tool, gives you this result with no warning.

## The finding that matters

Both molecular crystals failed the same way, and the direction is diagnostic.

*urea* (P-4̄2₁m, H-bonded chains along **c**): the **a**-axis — *between* the
chains, held by van der Waals — expanded 14% while the chain axis contracted
3%. Volume rose monotonically 1.000 → 1.250 with pressure sliding one way
from +0.52 to −0.52 GPa.

*Cu(acac)₂* (P2₁/c, stacked molecular layers): the **b**-axis — the 4.688 Å
direction *between* layers — grew 12.6%, the largest of the three. Same
monotonic volume climb, same one-way pressure.

In both cases the failing direction is the one held by dispersion, not by
covalent or ionic bonding. MACE-MP is trained on MPtrj — 1.6M structures, all
inorganic crystalline, no molecular or hydrogen-bonded data — at the PBE level,
which has essentially no van der Waals attraction. This is the documented
weakness of inorganic-trained foundation models, reproduced from first
principles by the tool.

### The A/B that confirms it

Same structure, same temperature, same seed, same step budget. Only `d3` changed.

| | without D3 | with D3 |
|---|---|---|
| NPT outcome | failed at step 568 | completed 1000 steps |
| V/V₀ trace | 1.000→1.015→1.057→1.115→1.172→1.219→**1.250** | 1.000→0.988→1.023→1.038→1.000→**0.967** |
| pressure | −0.52 GPa, one-way | ±0.6 GPa, changes sign |

The proof is not that it survived — it is that the volume **oscillates around
1.0 instead of climbing**, and the pressure changes sign. That is a crystal in
equilibrium with a barostat, not one coming apart. D3 adds 59 meV/atom of
binding to urea.

## Why 0 K relaxation proves nothing

Every relaxation matched experiment to better than 1%, including both
structures that then disintegrated at temperature. urea relaxed to 0.42% and
came apart 0.4 ps later.

**A 0 K relaxation cannot tell you whether a model can hold a structure
together.** Only the finite-temperature run can, and only the volume guard
stopped the harness from averaging over an expanding crystal and reporting a
confident, meaningless lattice parameter.

## MgO in detail — the passing case

3×3×3 supercell (216 atoms), 800 production steps at 297.15 K, float32.

| | value | vs experiment (4.212 Å) |
|---|---|---|
| a | 4.2744 ± 0.0058 Å | +1.48% |
| b | 4.2709 ± 0.0050 Å | +1.40% |
| c | 4.2723 ± 0.0032 Å | +1.43% |
| mean T | 295.3 ± 7.8 K | target 297.15 ✓ |
| density | 3.432 g/cm³ | exp 3.58 |

The flexible cell **stayed cubic** — a, b, c agree to 0.008 Å, inside the error
bars, with all six cell degrees of freedom free. Nothing enforced that; a
broken cell transform or mistuned barostat would show up here as spurious
anisotropy.

Thermal expansion is real: 4.2535 Å at 0 K → 4.2724 Å at 297 K, i.e. linear
α ≈ 1.5×10⁻⁵ K⁻¹ against an experimental ~1.04×10⁻⁵. Right order, mildly
overestimated — which is also why the error grows from +0.99% at 0 K to +1.43%
at temperature.

## Precision policy, now measured

Spec §6 permits float32 for throughput if it passes an NVE energy-conservation
check. It does, decisively — same 300-step NVE, MgO 216 atoms:

| | drift (meV/atom) | oscillation spread | mean T | wall |
|---|---|---|---|---|
| float64 | 0.0055 | 0.0138 | 247.9 K | 864 s |
| float32 | 0.0054 | 0.0141 | 247.9 K | **494 s** |

Indistinguishable conservation, temperature identical to 0.1 K, **1.75×
faster**. Use float32 for MD, float64 for relaxation (tight force convergence).

Throughput, 216-atom cell, CPU: 3.93 s/eval float64, 1.70 s float32.

**Apple GPU (MPS) is unusable** with `mace-torch` 0.3.16: the checkpoint holds
float64 tensors and MACE loads directly to the target device, so
`torch.load(map_location="mps")` fails inside `mace/calculators/mace.py:226`.
Upstream, not ours.

## Caveats

- **Runs are short.** 800 production steps ≈ 0.8 ps. Enough to distinguish a
  crystal that holds from one that does not; not enough for converged
  finite-temperature averages.
- **Relaxations did not converge** for urea and Cu(acac)₂ — both hit their step
  cap (`converged=False`, reported honestly). Molecular crystals have soft
  librational modes that gradient optimisers grind on.
- **Relaxation is athermal.** Comparing a 0 K relaxed cell against a crystal
  measured at 296 K understates the model's overestimate by roughly the thermal
  expansion — for MgO, ~0.3% linear.
- **urea+D3 breaks tetragonal symmetry**: a−b = 0.043 Å over the second half,
  where P-4̄2₁m requires a = b exactly. Small but systematic. Unresolved
  whether that is the short trajectory or the model.
- **One model, three structures.** `chgnet`, `orb-v3`, `mattersim` have never
  run. MOFSimBench rates orb-v3 and MatterSim *above* MACE-MP on metal-organic
  frameworks, so these failures are a MACE-MP result, not an MLIP result.
- **No MOF tested.** `mof5` remains uncurated, and MOFs are central to the
  target chemistry.
- **Thermal expansion** (spec §15 criterion 3) never run with a real MLIP.

## What the engine got right

Working correctly under real physics, verified rather than assumed: flexible-cell
NPT preserving cubic symmetry unaided; guards catching both molecular-crystal
failures at exactly the threshold and writing the offending frame; block-averaged
error bars from 640 correlated samples; full provenance including the truthful
`dtype` record; per-reference temperatures; and the D3 composition — built in
Task 4 and never executed until now — answering a real scientific question
cleanly on first use.


---

# Three-model comparison (2026-08-26, later the same day)

`mace-mp`, `orb-v3` and `mattersim` installed and run on the same structures,
same temperatures, same seed, same step budget, all with D3.

## 0 K relaxation — every model is excellent, and it means nothing

| model + D3 | MgO | urea | Cu(acac)₂ | converged | Cu(acac)₂ time |
|---|---|---|---|---|---|
| MACE-MP | — | 0.51% | 0.017% | urea hit the cap | 8.3 min |
| orb-v3 | — | — | **0.006%** | yes | **1.8 min** |
| mattersim | 0.024% | 0.137% | 0.020% | yes | 1.9 min |

orb-v3 and mattersim are 4-5x faster than MACE and both converge where MACE
grinds against the step cap.

## 190 K NPT on Cu(acac)₂ — every model fails, the same way

| model + D3 | a | **b** | c | β | volume | outcome |
|---|---|---|---|---|---|---|
| MACE-MP | −2.6% | **+11.5%** | −3.1% | −5.6° | +5.1% | completed, **no guard fired** |
| orb-v3 | −2.5% | **+8.5%** | −4.8% | −1.1° | +0.8% | completed, **no guard fired** |
| mattersim | −3.4% | **+9.1%** | −7.3% | −2.7° | −2.2% | min_image trip at step 760 |

Three independently trained potentials, three architectures, and every one
expands **b** -- the 4.688 Å axis *between* molecular layers -- by 7-11% while
the other axes contract to compensate. The volume ends up roughly right in
every case, which is precisely why the volume guard never fired.

**This is not a model-selection problem.** Interlayer packing in a layered
molecular coordination crystal is a systematic weakness of current universal
MLIPs. Treat any finite-temperature cell for this class of system as
unvalidated until checked against experiment.

## The cell-shape guard came from this

`volume_drift` watches V/V0 and `skew` watches angles; a cell where one axis
grows while another shrinks passes both. Replayed against the three real
measurements above, `cell_shape` (default 0.05) fires on all three and
`volume_drift` on none. The threshold discriminates rather than being fitted:
the runs that were CORRECT stay well inside it (MgO 0.14% axis fluctuation at
297 K, urea+D3 +1.8%). Armed by `md()` only -- a relaxation is supposed to
change cell shape.

## Two guard findings from real chemistry

**The coordination guard false-positives on chelating ligands.** mattersim on
Cu(acac)₂ tripped `coordination 4 -> 5` at step 300 -- on a chelate ring
**carbon at 2.576 Å** against a 2.600 Å cutoff, 0.024 Å inside, while all four
donor oxygens sat unchanged at 1.88-1.99 Å. Covalent radii make the Cu-C
threshold *wider* than Cu-O even though a real Cu-C bond is no longer. Chelate
ring carbons are geometrically forced near the metal, so they sit just outside
a threshold thermal motion can cross. Affects acac, en, EDTA, porphyrins and
MOF carboxylates -- most coordination chemistry.

**The orb-v3 factory had never been executed.** It referenced
`orb_models.forcefield.calculator` and `pretrained.orb_v3` -- an import path
and a function name that never existed in any released orb-models.
`available_models()` reported it available throughout, because that only
checks the package imports. `xtal info --verify` exists now and constructs
each calculator for real.

## Environment: a genuine hard conflict, but avoidable

`mace-torch` pins `e3nn==0.4.4`; `mattersim` requires `e3nn>=0.5.0`.
Unsatisfiable together -- no resolver fixes it. But `orb-models` and `chgnet`
declare no e3nn and do not import it at runtime, so **mace + orb-v3 + chgnet
coexist in one environment**. Since orb-v3 outperforms both MACE and mattersim
here and is 4.6x faster than MACE, the practical answer is orb-v3 as default,
MACE alongside it, and mattersim only in its own environment if wanted.


---

# MOF-5: the first MOF, and it sharpens the failure boundary

orb-v3 + D3, COD 1516287 at its own 280 K, 424 atoms, no supercell needed.

| | value | vs experiment (25.825 Å) |
|---|---|---|
| a | 25.9086 ± 0.0102 Å | **+0.324%** |
| b | 25.8922 ± 0.0071 Å | +0.260% |
| c | 25.9410 ± 0.0064 Å | +0.449% |
| α, β, γ | 90.107, 89.995, 89.925° | within 0.11° |
| mean T | 278.4 ± 2.9 K | target 280 ✓ |

Completed, no guard fired, cubic symmetry preserved to 0.032 Å out of 25.9
(0.13%). Well inside MOF-5's 4% tolerance. Relaxation was +0.235% in 4.2 min.

## What this changes

Cu(acac)₂ failed with every model at 7-11.5%. MOF-5 passes at 0.32%. Both are
metal-organic, so "metal-organic is hard for MLIPs" is the wrong reading. The
distinction is what holds the structure together **in the direction that
fails**:

| system | type | cohesion where it matters | result |
|---|---|---|---|
| MOF-5 | 3D framework | coordination bonds in every direction | **+0.32%** |
| Cu(acac)₂ | molecular crystal | van der Waals between layers | +8.5-11.5%, all models |

MOF-5 is an extended net -- Zn₄O clusters bridged by terephthalate, bonded
throughout. Cu(acac)₂ is discrete molecules stacked by dispersion. The models
are accurate on what resembles their training corpus (MPtrj: entirely extended
inorganic crystals) and inaccurate where cohesion is van der Waals.

**Practical consequence: MOF frameworks are within reach of current universal
MLIPs; molecular coordination crystals are not.** That is a constraint on
sub-project 2, since CSP on molecular crystals depends on exactly the packing
energies these models get wrong.

## A symmetry note for frameworks

The relaxation reported `Fm-3m (225) -> P1 (1)`. That is tolerance, not
physics: the cell stayed cubic to five decimals and atoms had moved 0.265 Å max
(0.092 Å mean) off their Wyckoff positions during an unconverged relaxation.
At `symprec=0.05` it is still Fm-3m. The default 1e-3 is tight for a 424-atom
framework. Re-check at a looser symprec before concluding anything, and
consider `fix_symmetry=True` for frameworks.


---

# Complete four-model relaxation screen (2026-08-27)

All with D3, float32, fmax=0.05, steps=250, each structure at its own reference
temperature.

| model + D3 | MgO | urea | Cu(acac)₂ | total | all converged |
|---|---|---|---|---|---|
| **orb-v3** | 0.024% | **0.131%** | **0.008%** | **2.9 min** | yes |
| mattersim | 0.024% | 0.137% | 0.020% | 3.1 min | yes |
| chgnet | 0.098% | 0.129% | 0.137% | 32.7 min | no (Cu(acac)₂) |
| mace-mp | 0.024% | 0.505% | 0.017% | 29.0 min | no (urea) |

## Recommendation: orb-v3 default, mattersim as cross-check

orb-v3 is best or tied-best on every structure, fastest overall, converges
everywhere, gave the best Cu(acac)₂ NPT result (b +8.5%, β −1.1° against
mattersim's +9.1%/−2.7° and MACE's +11.5%/−5.6°), and passed MOF-5 at +0.32%.

orb-v3 and mattersim are near-equivalent on relaxation -- 0.008% vs 0.020% is
not meaningful at fmax=0.05. The finite-temperature test is what separates
them, which is consistent with everything else in this document: relaxation
does not discriminate.

## Cross-model agreement is the sanity check when there is no reference

The models cluster tightly where they are right and spread where they are
wrong, *without needing the experimental answer to tell*:

- **MgO**: orb-v3, mattersim and mace-mp all give 4.211 Å exactly. Trustworthy.
- **urea**: orb-v3 5.5893/4.6804, chgnet 5.5892/4.6804, mattersim 5.5897/4.6810
  -- agreement to the fourth decimal. mace-mp alone sits at 5.5814/4.6623 and
  fails to converge.
- **Cu(acac)₂ at 190 K**: b spreads across +8.5%, +9.1%, +11.5%. That spread
  *is* the warning, and it is visible with no experiment in hand.

For CSP, where by definition there is no experimental structure to compare
against, running two independently-trained models and checking they agree is
the cheapest available guard against a confidently wrong answer.

## mace-mp is the consistent outlier

Worst on urea by 4x, slowest or second slowest everywhere, fails to converge on
urea, and worst on the Cu(acac)₂ NPT. It remains useful as a third opinion but
should not be a first reach.
