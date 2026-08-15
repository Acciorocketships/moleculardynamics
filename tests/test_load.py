import numpy as np
import pytest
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

CARBON_NO_H_CIF = """data_C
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
C2 C 0.25 0.25 0.25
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


def test_carbon_without_hydrogen_rejected(tmp_path):
    with pytest.raises(MissingHydrogenError):
        load(_write(tmp_path, "c.cif", CARBON_NO_H_CIF))


def test_auto_supercell_meets_min_image(tmp_path):
    atoms = load(_write(tmp_path, "mgo.cif", MGO_CIF), cutoff=6.0)
    assert perpendicular_widths(atoms.cell[:]).min() >= 2 * 6.0 + 0.5


def test_min_image_raises_when_auto_off():
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    with pytest.raises(CellTooSmallError):
        ensure_min_image(a, cutoff=6.0, auto=False)


def test_save_round_trip(tmp_path):
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    save(a, tmp_path / "cu.extxyz")
    b = load(tmp_path / "cu.extxyz")
    assert np.allclose(a.cell.cellpar(), b.cell.cellpar(), atol=1e-8)
