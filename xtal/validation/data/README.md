# Validation reference CIFs

This directory holds the curated experimental crystal structures that
`xtal/validation/references.py`'s `source="cod"` entries load. It is
intentionally empty of `.cif` files right now — see "Status" below.

## Expected contents

One file per COD-sourced `ReferenceEntry` in `xtal/validation/references.py`,
named `<entry.name>.cif`:

- `mgo.cif` — MgO, periclase
- `quartz.cif` — SiO2, alpha-quartz (low quartz)
- `urea.cif` — CO(NH2)2
- `naphthalene.cif` — C10H8
- `calcite.cif` — CaCO3
- `mof5.cif` — MOF-5 / IRMOF-1, Zn4O(BDC)3
- `cu_acac2.cif` — Cu(C5H7O2)2, copper(II) acetylacetonate

`cu_test` is a builtin entry (built in code via `ase.build.bulk`, see
`references.py::_build_cu`) and never reads a file from here.

## Curation requirements (do this before adding a file)

Each file must be a genuine, verified determination pulled from the
Crystallography Open Database (https://www.crystallography.net/cod/) — never
fabricated, never reconstructed from memory or from a paper's reported cell
parameters alone. A plausible-looking but wrong lattice constant here would
silently poison every future model-vs-experiment comparison that reads it.

Steps (see task-13-brief.md, Step 5, for the full procedure):

1. Search COD by formula or mineral name; prefer room-temperature, ordered
   (non-disordered) determinations.
2. Save as `<name>.cif` in this directory.
3. Load it through `xtal.validation.references.load_reference` and confirm
   `atoms.cell.cellpar()` matches the entry's `expected_cellpar` (where one
   is given) within ~1%.
4. If the loader raises `DisorderError` or `MissingHydrogenError`, that CIF
   determination is unsuitable — pick a different (ordered, or
   neutron/low-temperature-refined) COD determination. Do not weaken the
   loader's checks to force a bad file through.
5. Record the source in a `SOURCES.md` in this directory, one line per file:
   name, COD ID, formula, and deposited cell parameters. (Not created yet —
   there is nothing real to put in it until step 1-4 happen for each entry.)

## Status

As of this task (validation harness, Task 13), no COD CIFs have been
downloaded — that curation step requires network access and crystallographic
judgement (picking between competing determinations) that is out of scope
for the harness itself and is being handled separately. Until a given
`<name>.cif` is added here, `load_reference` raises `FileNotFoundError` for
that entry, naming the missing file — which is the correct, honest behaviour,
not a bug.
