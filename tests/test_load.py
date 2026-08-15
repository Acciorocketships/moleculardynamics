import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from xtal.structure import (load, save, spacegroup_of, ensure_min_image,
                            DisorderError, MissingHydrogenError, CellTooSmallError,
                            perpendicular_widths)

MGO_CIF = """data_MgO
_cell_length_a 4.212
_cell_length_b 4.212
_cell_length_c 4.212
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Mg1 Mg 0.0 0.0 0.0
Mg2 Mg 0.5 0.5 0.0
Mg3 Mg 0.5 0.0 0.5
Mg4 Mg 0.0 0.5 0.5
O1 O 0.5 0.0 0.0
O2 O 0.0 0.5 0.0
O3 O 0.0 0.0 0.5
O4 O 0.5 0.5 0.5
"""

# Standalone literal (not derived from MGO_CIF via .replace()) — same MgO
# rock-salt structure, but one Mg site is only half-occupied. This is the
# minimal, self-contained way to express a disordered CIF: pymatgen's
# CifParser must report is_ordered == False on it (verified separately).
DISORDERED_CIF = """data_MgO_disordered
_cell_length_a 4.212
_cell_length_b 4.212
_cell_length_c 4.212
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Mg1 Mg 0.0 0.0 0.0 0.5
Mg2 Mg 0.5 0.5 0.0 1.0
Mg3 Mg 0.5 0.0 0.5 1.0
Mg4 Mg 0.0 0.5 0.5 1.0
O1 O 0.5 0.0 0.0 1.0
O2 O 0.0 0.5 0.0 1.0
O3 O 0.0 0.0 0.5 1.0
O4 O 0.5 0.5 0.5 1.0
"""

# Full conventional diamond-cubic cell (all 8 basis atoms of the FCC lattice
# + 2-atom motif), so every carbon genuinely has 4 covalent neighbours at
# ~1.545 A under mic. A 2-atom primitive-motif-only cell (just the two
# fractional sites) is NOT enough here: atoms.get_all_distances(mic=True)
# returns only the single nearest periodic image per atom pair, so with only
# 2 atoms in the cell each carbon would appear to have just 1 neighbour --
# silently defeating the coordination check below. Verified computationally
# that this 8-atom cell gives neighbour count 4 for every atom.
CARBON_NO_H_CIF = """data_diamond
_cell_length_a 3.567
_cell_length_b 3.567
_cell_length_c 3.567
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.0 0.0 0.0
C2 C 0.0 0.5 0.5
C3 C 0.5 0.0 0.5
C4 C 0.5 0.5 0.0
C5 C 0.25 0.25 0.25
C6 C 0.25 0.75 0.75
C7 C 0.75 0.25 0.75
C8 C 0.75 0.75 0.25
"""

# Two carbons ~1.54 A apart (a stripped-methyl/aromatic C-C bond length) in a
# large, otherwise-empty 20 A cubic box. Each carbon has exactly 1 covalent
# neighbour (the other carbon) -- below the <=2 threshold, so this represents
# genuinely stripped hydrogens (not diamond/graphite/carbonate). Standalone
# literal, same style as DISORDERED_CIF.
STRIPPED_HYDROGEN_CIF = """data_stripped_C
_cell_length_a 20.0
_cell_length_b 20.0
_cell_length_c 20.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.5 0.5 0.5
C2 C 0.577 0.5 0.5
"""

# Trigonal-planar CO3 unit (carbonate-like): one carbon bonded to 3 oxygens
# at ~1.28 A, 120 degrees apart, no hydrogen anywhere -- in a large 20 A box
# so no spurious periodic contacts. C has 3 neighbours, above the threshold,
# so this must be ACCEPTED by load() (this is the calcite/CaCO3 case that
# motivated the coordination-based heuristic).
CARBONATE_LIKE_CIF = """data_carbonate_like
_cell_length_a 20.0
_cell_length_b 20.0
_cell_length_c 20.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.5 0.5 0.5
O1 O 0.564 0.5 0.5
O2 O 0.468 0.555426 0.5
O3 O 0.468 0.444574 0.5
"""


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_load_mgo(tmp_path):
    atoms = load(_write(tmp_path, "mgo.cif", MGO_CIF))
    assert len(atoms) == 8
    assert atoms.pbc.all()
    assert np.allclose(atoms.cell.cellpar(), [4.212] * 3 + [90] * 3, atol=1e-6)
    assert "225" in atoms.info["spacegroup"]  # Fm-3m detected despite P1 CIF


def test_partial_occupancy_rejected(tmp_path):
    with pytest.raises(DisorderError):
        load(_write(tmp_path, "bad.cif", DISORDERED_CIF))


def test_diamond_carbon_accepted(tmp_path):
    # Diamond: every carbon has 4 covalent neighbours -- hydrogen-free and
    # legitimate. The naive "C present, H absent" test would wrongly reject
    # this; the coordination-based check must accept it.
    atoms = load(_write(tmp_path, "diamond.cif", CARBON_NO_H_CIF))
    assert len(atoms) == 8
    assert set(atoms.get_chemical_symbols()) == {"C"}


def test_stripped_hydrogen_carbon_rejected(tmp_path):
    with pytest.raises(MissingHydrogenError):
        load(_write(tmp_path, "stripped.cif", STRIPPED_HYDROGEN_CIF))


def test_carbonate_like_carbon_accepted(tmp_path):
    # Calcite/CaCO3-like: C bonded to 3 O, no H anywhere -- legitimate and
    # must be accepted (this is the case that motivated the coordination
    # heuristic over a blunt "C without H" check).
    atoms = load(_write(tmp_path, "carbonate.cif", CARBONATE_LIKE_CIF))
    assert len(atoms) == 4
    assert set(atoms.get_chemical_symbols()) == {"C", "O"}


def test_auto_supercell_meets_min_image(tmp_path):
    atoms = load(_write(tmp_path, "mgo.cif", MGO_CIF), cutoff=6.0)
    assert perpendicular_widths(atoms.cell[:]).min() >= 2 * 6.0 + 0.5


def test_min_image_raises_when_auto_off():
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    with pytest.raises(CellTooSmallError):
        ensure_min_image(a, cutoff=6.0, auto=False)


def test_min_image_uses_perpendicular_width_not_vector_length():
    # Deliberately skewed cell: every lattice VECTOR is longer than
    # 2*cutoff+margin, but the true perpendicular width (distance between
    # opposite faces) is not. A buggy implementation that checked
    # np.linalg.norm(cell, axis=1) instead of perpendicular_widths would
    # wrongly conclude this cell is big enough -- this test would catch that
    # regression, unlike the orthogonal fixtures above (MGO_CIF, cubic Cu)
    # where width == length and can't discriminate the two implementations.
    need = 2 * 6.0 + 0.5  # 12.5
    a, c = 13.0, 20.0
    theta = np.radians(65)
    cell = np.array([[a, 0.0, 0.0],
                      [a * np.cos(theta), a * np.sin(theta), 0.0],
                      [0.0, 0.0, c]])
    lengths = np.linalg.norm(cell, axis=1)
    widths = perpendicular_widths(cell)
    assert (lengths > need).all()       # every vector clears the bar...
    assert widths.min() < need          # ...but the true min width doesn't

    atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=True)

    with pytest.raises(CellTooSmallError):
        ensure_min_image(atoms, cutoff=6.0, auto=False)

    grown = ensure_min_image(atoms, cutoff=6.0, auto=True)
    assert perpendicular_widths(grown.cell[:]).min() >= need


def test_save_round_trip(tmp_path):
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    save(a, tmp_path / "cu.extxyz")
    b = load(tmp_path / "cu.extxyz")
    assert np.allclose(a.cell.cellpar(), b.cell.cellpar(), atol=1e-8)
