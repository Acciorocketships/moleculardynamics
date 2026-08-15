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
    expected_cellpar: Optional[tuple] = None   # cross-check where well known
    tolerance_pct: float = 3.0
    tags: frozenset = frozenset()
    builder: Optional[Callable[[], Atoms]] = None
    notes: str = ""


def _build_cu() -> Atoms:
    # 3x3x3 (not 2x2x2): the conventional FCC cell is a=3.615 A, so a 2x2x2
    # repeat is only 7.23 A on a side -- smaller than EMT's own min-image
    # requirement (2*cutoff(5.0) + 0.5 margin = 10.5 A). relax()'s min_image
    # guard would trip on the very first call, before md() is ever reached,
    # defeating the point of an end-to-end harness self-test. 3x3x3 gives
    # 10.845 A, clearing the same 10.5 A threshold with the same margin as
    # tests/conftest.py's shared `cu` fixture (10.8 A cubic at a=3.6),
    # confirmed already fast and guard-clean across the rest of this suite.
    from ase.build import bulk
    return bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3))


REFERENCES: list[ReferenceEntry] = [
    ReferenceEntry("cu_test", "builtin", (3.615 * 3,) * 3 + (90.0,) * 3,
                   tolerance_pct=3.0, tags=frozenset({"test"}),
                   builder=_build_cu, notes="EMT-compatible harness self-test"),
    ReferenceEntry("mgo", "cod", (4.212, 4.212, 4.212, 90, 90, 90),
                   tags=frozenset({"smoke", "full"}),
                   notes="periclase; ionic baseline — if this fails, stop"),
    ReferenceEntry("quartz", "cod", (4.913, 4.913, 5.405, 90, 90, 120),
                   tags=frozenset({"full"}),
                   notes="alpha-quartz; anisotropic expansion, classic data"),
    ReferenceEntry("urea", "cod", (5.582, 5.582, 4.686, 90, 90, 90),
                   tags=frozenset({"smoke", "full"}),
                   notes="H-bonded organic; superbly characterized"),
    ReferenceEntry("naphthalene", "cod", None, tags=frozenset({"full"}),
                   notes="vdW organic; the D3 sensitivity showcase; P2_1/a"),
    ReferenceEntry("calcite", "cod", (4.988, 4.988, 17.061, 90, 90, 120),
                   tags=frozenset({"full"}),
                   notes="negative alpha along a — a sign test, not just magnitude"),
    ReferenceEntry("mof5", "cod", None, tolerance_pct=4.0,
                   tags=frozenset({"full"}),
                   notes="IRMOF-1; negative thermal expansion; metal-organic"),
    ReferenceEntry("cu_acac2", "cod", None, tags=frozenset({"smoke", "full"}),
                   notes="Cu(acac)2 molecular coordination crystal — closest to "
                         "target chemistry; use deposited cell as reference"),
]


def get_references(tag: str) -> list[ReferenceEntry]:
    return [e for e in REFERENCES if tag in e.tags]


def load_reference(entry: ReferenceEntry, cutoff: float | None = None) -> Atoms:
    from ..structure import load
    if entry.source == "builtin":
        atoms = entry.builder()
        atoms.pbc = True
        return atoms
    cif = _DATA / f"{entry.name}.cif"
    if not cif.exists():
        raise FileNotFoundError(
            f"{cif} missing — run the curation step in Task 13 Step 5 "
            f"(download from COD, verify cellpar). Notes: {entry.notes}")
    return load(cif, cutoff=cutoff)
