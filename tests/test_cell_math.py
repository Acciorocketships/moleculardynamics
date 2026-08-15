import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from xtal.structure import (standard_cell, perpendicular_widths, npt_flip,
                            is_upper_triangular, make_supercell)


def triclinic_atoms():
    # Cu fcc primitive cell: rhombohedral, all angles 60 deg — genuinely non-orthogonal
    a = bulk("Cu", "fcc", a=3.6)
    a.rattle(0.01, seed=1)
    return a


def test_standard_cell_preserves_cellpar_and_geometry():
    a = triclinic_atoms()
    b = standard_cell(a)
    assert np.allclose(a.cell.cellpar(), b.cell.cellpar(), atol=1e-10)
    # lower-triangular rows: a along x, b in xy-plane
    c = b.cell[:]
    assert abs(c[0, 1]) < 1e-10 and abs(c[0, 2]) < 1e-10 and abs(c[1, 2]) < 1e-10
    # internal geometry unchanged: same interatomic distance matrix
    assert np.allclose(a.get_all_distances(mic=True), b.get_all_distances(mic=True), atol=1e-8)


def test_perpendicular_widths_cubic():
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    assert np.allclose(perpendicular_widths(a.cell[:]), [3.6, 3.6, 3.6], atol=1e-10)


def test_perpendicular_widths_skewed_smaller_than_lengths():
    # 60-degree shear: width must be length * sin(60)
    cell = np.array([[4.0, 0, 0], [4.0 * 0.5, 4.0 * np.sqrt(3) / 2, 0], [0, 0, 5.0]])
    w = perpendicular_widths(cell)
    assert w[0] == pytest.approx(4.0 * np.sqrt(3) / 2, abs=1e-9)
    assert w[2] == pytest.approx(5.0, abs=1e-9)


def test_npt_flip_is_upper_triangular_and_involutive():
    a = standard_cell(triclinic_atoms())
    a.set_velocities(np.random.default_rng(0).normal(size=(len(a), 3)) * 0.01)
    f = npt_flip(a)
    assert is_upper_triangular(f.cell[:])
    back = npt_flip(f)
    assert np.array_equal(back.cell[:], a.cell[:])
    assert np.array_equal(back.positions, a.positions)
    assert np.array_equal(back.get_velocities(), a.get_velocities())
    # same crystal: distance matrix invariant under the relabeling
    assert np.allclose(f.get_all_distances(mic=True), a.get_all_distances(mic=True), atol=1e-8)


def test_npt_flip_preserves_no_momenta():
    """npt_flip on atoms without velocities must not introduce a momenta array."""
    a = standard_cell(triclinic_atoms())
    assert 'momenta' not in a.arrays
    f = npt_flip(a)
    assert 'momenta' not in f.arrays


def test_make_supercell_scales_widths():
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    s = make_supercell(a, (2, 3, 1))
    assert len(s) == len(a) * 6
    assert np.allclose(perpendicular_widths(s.cell[:]), [7.2, 10.8, 3.6], atol=1e-9)


def test_standard_cell_rotates_velocities_consistently_with_positions():
    """standard_cell's reorientation is a pure rotation R of the whole
    system (cellpar_to_cell preserves lengths/angles exactly). Velocities
    are Cartesian vectors attached to atoms just like positions, so they
    must rotate by that same R -- a structure carrying velocities that
    isn't already in standard orientation (a warm-restart frame, e.g.)
    must not come out with positions in the new frame but velocities still
    expressed in the old one.

    Deliberately non-standard-orientation cell: rows are a permutation of a
    standard cubic cell (a along y, b along x, c along z), so standard_cell
    must apply a genuine 90-degree rotation, not a no-op.
    """
    cell = [[0.0, 4.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0]]
    atoms = Atoms("Cu2", positions=[[0.0, 2.0, 0.0], [1.0, 1.0, 1.0]],
                  cell=cell, pbc=True)
    v = np.array([[1.0, 0.0, 0.0], [0.0, 0.7, -0.3]])
    atoms.set_velocities(v)

    out = standard_cell(atoms)

    # Recover the rotation R purely from how the CELL was reoriented, then
    # check positions and velocities both transform by that same R -- the
    # discriminating check is that velocities use the SAME R positions do,
    # not some independent (or absent) transform.
    old_cell = np.array(atoms.cell[:])
    new_cell = np.array(out.cell[:])
    R = new_cell.T @ np.linalg.inv(old_cell.T)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)  # sanity: R is a rotation

    expected_positions = (R @ atoms.positions.T).T
    expected_velocities = (R @ atoms.get_velocities().T).T
    assert np.allclose(out.positions, expected_positions, atol=1e-10)
    assert np.allclose(out.get_velocities(), expected_velocities, atol=1e-10)
    # Concrete, human-checkable instance of the same fact (matches the
    # reviewer's reproduction: (0,2,0) -> (2,0,0) under this exact cell).
    assert np.allclose(out.positions[0], [2.0, 0.0, 0.0], atol=1e-10)
    assert np.allclose(out.get_velocities()[0], [0.0, 1.0, 0.0], atol=1e-10)
