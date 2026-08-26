"""Curated reference set. Sources: Crystallography Open Database (COD) or
builders from published lattice parameters — CSD entries are NOT
redistributable. expected_cellpar=None means: compare against the deposited
experimental cell read from the CIF itself (the right reference regardless).

The `source="cod"` entries' CIFs are NOT bundled in this repo (see
xtal/validation/data/README.md) — curating them requires network access to
the Crystallography Open Database and crystallographic judgement (choosing
between competing determinations) that is handled separately from this
harness. load_reference() raises a clear FileNotFoundError for any of them
until the corresponding data/<name>.cif is added; that is the correct
behaviour today, not a bug in this module."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
from ase import Atoms

_DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class ReferenceEntry:
    name: str
    source: str                 # "cod" (data/<name>.cif) | "builtin"
    # ALWAYS the deposited SINGLE cell -- never pre-scaled to match a
    # supercell. One convention for the whole table: cu_test used to carry
    # (3.615*3,)*3 to match its own builder's 3x3x3 repeat while every COD
    # entry carried the unscaled deposited value, two conventions living in
    # one table (invisible only because cu_test was the sole executable
    # entry). The harness divides the loaded cell by the supercell
    # repetition that loading actually applied, so entries here must not
    # anticipate it.
    expected_cellpar: Optional[tuple] = None   # cross-check where well known
    tolerance_pct: float = 3.0     # on a, b, c (spec section 15: within 3%)
    # On alpha, beta, gamma. Absolute degrees, not percent: a percentage on
    # an angle near 90 is meaningless (and near 0 it is unbounded). Spec
    # section 15 says "every cell parameter within 3%"; 3 degrees is the
    # angle analogue of that, per-entry overridable like tolerance_pct.
    tolerance_deg: float = 3.0
    tags: frozenset = frozenset()
    builder: Optional[Callable[[], Atoms]] = None
    notes: str = ""
    # Temperature of the DEPOSITED determination, in K. The harness runs
    # its MD here rather than at a hardcoded 300 K: comparing a 300 K
    # simulation against a cell measured at 100 K builds a thermal
    # expansion offset straight into the error. COD has no
    # room-temperature Cu(acac)2 -- its holdings are a 100 K pressure
    # series plus one at 190 K -- which is exactly how this gap surfaced.
    temperature_K: float = 300.0


def _build_cu() -> Atoms:
    """The DEPOSITED conventional FCC Cu cell (a=3.615 A, 4 atoms).

    Deliberately NOT pre-repeated. Every reference now goes through
    load_reference()'s own ensure_min_image() call, which expands it to
    whatever the requesting model's cutoff needs and records the factor in
    atoms.info["supercell_reps"] so the harness can divide it back out. For
    EMT (2*5.0 + 0.5 = 10.5 A) that is a (3,3,3) repeat -> 10.845 A, 108
    atoms: identical to the 3x3x3 this builder used to hardcode, but now
    the deposited cell and the expansion are separate, visible facts rather
    than one pre-multiplied number that had to be matched by hand in
    expected_cellpar.
    """
    from ase.build import bulk
    return bulk("Cu", "fcc", a=3.615, cubic=True)


REFERENCES: list[ReferenceEntry] = [
    ReferenceEntry("cu_test", "builtin", (3.615,) * 3 + (90.0,) * 3,
                   tolerance_pct=3.0, tags=frozenset({"test"}),
                   builder=_build_cu, notes="EMT-compatible harness self-test"),
    ReferenceEntry("mgo", "cod", (4.212, 4.212, 4.212, 90, 90, 90),
                   tags=frozenset({"smoke", "full"}), temperature_K=297.15,
                   notes="periclase; ionic baseline — if this fails, stop. "
                         "COD 9000490, deposited a=4.211 A at 297.15 K"),
    ReferenceEntry("quartz", "cod", (4.913, 4.913, 5.405, 90, 90, 120),
                   tags=frozenset({"full"}),
                   notes="alpha-quartz; anisotropic expansion, classic data"),
    ReferenceEntry("urea", "cod", (5.582, 5.582, 4.686, 90, 90, 90),
                   tags=frozenset({"smoke", "full"}), temperature_K=296.0,
                   notes="H-bonded organic; superbly characterized. "
                         "COD 1544223, deposited 5.589/4.680 A at 296 K"),
    ReferenceEntry("naphthalene", "cod", None, tags=frozenset({"full"}),
                   notes="vdW organic; the D3 sensitivity showcase; P2_1/a"),
    ReferenceEntry("calcite", "cod", (4.988, 4.988, 17.061, 90, 90, 120),
                   tags=frozenset({"full"}),
                   notes="negative alpha along a — a sign test, not just magnitude"),
    ReferenceEntry("mof5", "cod", None, tolerance_pct=4.0,
                   tags=frozenset({"full"}), temperature_K=280.0,
                   notes="IRMOF-1/MOF-5; negative thermal expansion; metal-organic. "
                         "COD 1516287 at 280 K, 424 atoms, cubic Fm-3m a=25.825 A -- "
                         "large enough that no supercell is needed at a 6 A cutoff. "
                         "COD 1516287-1516294 is a 120-500 K series: a shrinks "
                         "25.8825 -> 25.7555 A as T rises, so the SIGN of the "
                         "expansion is itself a discriminating test."),
    ReferenceEntry("cu_acac2", "cod", None, tags=frozenset({"smoke", "full"}),
                   temperature_K=190.0,
                   notes="Cu(acac)2 molecular coordination crystal — closest to "
                         "target chemistry; use deposited cell as reference. "
                         "COD 4316509 at 190 K: COD has no room-temperature "
                         "determination, so this runs at 190 K"),
]


def get_references(tag: str) -> list[ReferenceEntry]:
    return [e for e in REFERENCES if tag in e.tags]


def load_reference(entry: ReferenceEntry, cutoff: float | None = None) -> Atoms:
    """Load a reference structure, expanded to satisfy `cutoff`'s minimum-image
    requirement if one is given.

    Builtins go through the same ensure_min_image() path as CIF entries
    (which get it inside load()) rather than baking a repeat into their
    builder, so that every entry -- builtin or COD -- returns the deposited
    cell scaled by a repetition recorded in atoms.info["supercell_reps"].
    That single convention is what lets the harness compare against the
    deposited single-cell expected_cellpar without one entry's numbers
    meaning something different from another's.
    """
    from ..structure import ensure_min_image, load
    if entry.source == "builtin":
        atoms = entry.builder()
        atoms.pbc = True
        if cutoff is not None:
            atoms = ensure_min_image(atoms, cutoff)
        return atoms
    cif = _DATA / f"{entry.name}.cif"
    if not cif.exists():
        raise FileNotFoundError(
            f"{cif} missing — run the curation step in Task 13 Step 5 "
            f"(download from COD, verify cellpar). Notes: {entry.notes}")
    return load(cif, cutoff=cutoff)
