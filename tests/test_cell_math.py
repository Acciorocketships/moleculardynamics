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
