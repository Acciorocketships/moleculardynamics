"""Structure loading, normalization, and cell mathematics."""
from __future__ import annotations
import numpy as np
from ase import Atoms
from ase.geometry import cellpar_to_cell


def standard_cell(atoms: Atoms) -> Atoms:
    """Rotate to ASE standard orientation (lower-triangular rows: a along x,
    b in the xy-plane) via exact cellpar reconstruction. Wraps coords into cell."""
    out = atoms.copy()
    scaled = atoms.get_scaled_positions(wrap=False)
    out.set_cell(cellpar_to_cell(atoms.cell.cellpar()))
    out.set_scaled_positions(scaled % 1.0)
    out.pbc = True
    return out


def perpendicular_widths(cell) -> np.ndarray:
    """Distance between opposite faces along each axis: w_i = V / |v_j x v_k|.
    THE min-image criterion — vector lengths overstate skewed cells."""
    c = np.asarray(cell, dtype=float)
    volume = abs(np.linalg.det(c))
    return np.array([volume / np.linalg.norm(np.cross(c[(i + 1) % 3], c[(i + 2) % 3]))
                     for i in range(3)])


def is_upper_triangular(cell, tol: float = 1e-10) -> bool:
    c = np.asarray(cell)
    return bool(abs(c[1, 0]) < tol and abs(c[2, 0]) < tol and abs(c[2, 1]) < tol)


def npt_flip(atoms: Atoms) -> Atoms:
    """Exact involution mapping the standard lower-triangular cell to the
    upper-triangular form ase.md.npt.NPT requires: relabel axes (a,b,c)->(c,b,a)
    and coordinates (x,y,z)->(z,y,x). Same crystal, no floating-point rotation.
    Velocities are cartesian: their components flip too."""
    out = atoms.copy()
    frac = atoms.get_scaled_positions(wrap=False)
    out.set_cell(atoms.cell[:][::-1, ::-1], scale_atoms=False)
    out.set_scaled_positions(frac[:, ::-1])
    if atoms.get_velocities() is not None:
        out.set_velocities(atoms.get_velocities()[:, ::-1])
    return out


def make_supercell(atoms: Atoms, reps: tuple[int, int, int]) -> Atoms:
    return atoms.repeat(reps)
