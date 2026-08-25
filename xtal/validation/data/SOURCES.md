# Reference structure provenance

Every CIF here was downloaded from the Crystallography Open Database and
verified before use. Nothing was written from memory or reconstructed by hand —
a plausible-looking wrong lattice constant in a validation reference would
silently poison every model comparison that ever uses it.

## Curation procedure

For each structure: search COD by formula, download every candidate, and
record formula, atom count, ordered/disordered, measurement temperature and
cell parameters. Then select on four criteria, in order:

1. **Ordered** — partial occupancy cannot be simulated and `load()` refuses it.
2. **Hydrogens present** for anything organic — X-rays barely scatter off H, so
   many determinations omit it, and for a hydrogen-bonded crystal that
   omission is fatal to the energetics.
3. **Temperature closest to where we intend to simulate**, and actually
   recorded in the file.
4. **Cell agrees with the independently-known literature value** carried in
   `references.py` as `expected_cellpar`.

Finally, confirm the file loads through `xtal.load()` with the expected space
group.

## Curated files

| file | COD ID | formula | T (K) | deposited cell (Å, °) | space group | literature cross-check |
|---|---|---|---|---|---|---|
| `mgo.cif` | 9000490 | MgO | 297.15 | 4.211 × 3, 90 × 3 | Fm-3m (225) | 4.212 — agrees to 0.02% |
| `urea.cif` | 1544223 | CH₄N₂O | 296 | 5.589, 5.589, 4.680, 90 × 3 | P-42₁m (113) | 5.582 / 4.686 — agrees to 0.13% |
| `cu_acac2.cif` | 4316509 | Cu(C₅H₇O₂)₂ | 190 | 10.314, 4.688, 11.323, 90, 92.263, 90 | P2₁/c (14) | deposited cell is the reference |

All three verified to load through `xtal.load()` with the space groups above,
hydrogens intact on the two organics, and no disorder.

## A note on Cu(acac)₂ and temperature

COD holds no room-temperature Cu(acac)₂. Its holdings are a 100 K pressure
series (COD 1551114–1551141) plus a single 190 K determination (4316509).

This is why `ReferenceEntry` carries `temperature_K` and the harness simulates
at the reference's own temperature rather than a hardcoded 300 K. Comparing a
300 K simulation against a cell measured at 190 K would bake a thermal
expansion offset straight into the reported error — an error attributed to the
model that is really an artefact of the comparison. The gap only became visible
when real structures were curated.

If a room-temperature determination is ever located (the CSD likely has one;
it is not redistributable here), prefer it and set `temperature_K` accordingly.

## Still uncurated

`quartz`, `naphthalene`, `calcite` and `mof5` are declared in `references.py`
under the `full` tag but have no CIF yet. `load_reference()` raises a
`FileNotFoundError` naming the missing file, and `xtal validate` records those
rows as `missing_reference` rather than failing the batch.

## Licensing

COD data is released into the public domain by its contributors, so these CIFs
are redistributable and are committed here. Each file retains the COD header
identifying its original publication; cite the underlying paper, not this repo,
if you use a structure.
