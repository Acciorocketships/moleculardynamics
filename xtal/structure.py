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
    out.set_cell(atoms.cell[:][::-1, ::-1], scale_atoms=False)
    out.positions = atoms.positions[:, ::-1]
    if 'momenta' in atoms.arrays:
        out.set_velocities(atoms.get_velocities()[:, ::-1])
    return out


def make_supercell(atoms: Atoms, reps: tuple[int, int, int]) -> Atoms:
    return atoms.repeat(reps)


import math
import warnings
from pathlib import Path
import ase.io
import spglib
from ase.data import covalent_radii


class DisorderError(ValueError):
    """CIF contains partially occupied sites — no valid way to place half an atom."""


class MissingHydrogenError(ValueError):
    """Organic carbon present but zero hydrogens — X-ray structures often omit H."""


class CellTooSmallError(ValueError):
    """Min perpendicular width < 2*cutoff: atom would see its own periodic image."""


def spacegroup_of(atoms: Atoms, symprec: float = 1e-3) -> str:
    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    return spglib.get_spacegroup(cell, symprec=symprec) or "P1 (1)"


def ensure_min_image(atoms: Atoms, cutoff: float, *, margin: float = 0.5,
                     auto: bool = True) -> Atoms:
    need = 2.0 * cutoff + margin
    widths = perpendicular_widths(atoms.cell[:])
    if widths.min() >= need:
        return atoms
    reps = tuple(max(1, math.ceil(need / w)) for w in widths)
    if not auto:
        raise CellTooSmallError(
            f"min perpendicular width {widths.min():.2f} Å < {need:.2f} Å "
            f"(2x cutoff {cutoff} + {margin}); need supercell {reps}")
    warnings.warn(f"auto-building {reps} supercell to satisfy min-image "
                  f"(widths {np.round(widths, 2)} Å, need {need:.2f} Å)")
    return make_supercell(atoms, reps)


def _check_hydrogens(atoms: Atoms) -> None:
    """Flag structures that are missing hydrogens the chemistry requires.

    Testing "carbon present, hydrogen absent" is too blunt: diamond (4
    covalent neighbours), graphite, and carbonate carbon (3 neighbours) are
    all legitimate hydrogen-free carbon environments — that naive test would
    refuse diamond, graphite, SiC, and carbonates. A methyl or aromatic
    carbon that has had its hydrogens stripped by an X-ray refinement instead
    drops to 1-2 neighbours. So flag under-coordination, not element absence:
    for each carbon, count neighbours j with
    d_ij < 1.25 * (covalent_radii[Z_i] + covalent_radii[Z_j]) (mic distance,
    excluding itself); <=2 such neighbours means likely-stripped hydrogens.
    The 1.25 factor is shared with a later task's coordination guard — keep
    them in sync.
    """
    symbols = atoms.get_chemical_symbols()
    c_idx = [i for i, s in enumerate(symbols) if s == "C"]
    h_idx = [i for i, s in enumerate(symbols) if s == "H"]
    if c_idx or h_idx:
        d = atoms.get_all_distances(mic=True)
    if c_idx:
        radii = covalent_radii[atoms.numbers]
        under_coordinated = []
        for i in c_idx:
            bond_cutoff = 1.25 * (radii[i] + radii)
            neighbor_mask = d[i] < bond_cutoff
            neighbor_mask[i] = False
            n = int(neighbor_mask.sum())
            if n <= 2:
                under_coordinated.append((i, n))
        if under_coordinated:
            detail = ", ".join(f"atom {i} has {n} neighbour(s)"
                               for i, n in under_coordinated)
            raise MissingHydrogenError(
                "carbon atom(s) under-coordinated for a hydrogen-free structure "
                "(diamond C has 4 neighbours, graphite/carbonate C has 3; <=2 "
                f"suggests stripped hydrogens): {detail}. Repairing H is out of "
                "scope; fix the input.")
    for i in h_idx:
        row = np.delete(d[i], i)
        nearest = row.min()
        if nearest > 1.3 or nearest < 0.7:
            warnings.warn(f"H atom {i}: nearest neighbor at {nearest:.2f} Å — "
                          "suspicious X-H geometry, check the input structure")


def _load_cif(path: Path) -> Atoms:
    from pymatgen.io.cif import CifParser
    from pymatgen.io.ase import AseAtomsAdaptor
    structure = CifParser(str(path)).parse_structures(primitive=False)[0]
    if not structure.is_ordered:
        bad = [f"{s.species} @ {np.round(s.frac_coords, 3)}"
               for s in structure.sites if not s.is_ordered]
        raise DisorderError(
            f"{path.name}: {len(bad)} partially occupied site(s): {bad[:5]}. "
            "MLIPs need whole atoms at definite sites; resolve the disorder first.")
    return AseAtomsAdaptor.get_atoms(structure)


def load(path, *, cutoff: float | None = None, auto_supercell: bool = True,
         symprec: float = 1e-3) -> Atoms:
    """Load, validate, and normalize a crystal structure."""
    path = Path(path)
    atoms = _load_cif(path) if path.suffix.lower() == ".cif" else ase.io.read(path)
    _check_hydrogens(atoms)
    atoms = standard_cell(atoms)
    if cutoff is not None:
        atoms = ensure_min_image(atoms, cutoff, auto=auto_supercell)
    atoms.info["spacegroup"] = spacegroup_of(atoms, symprec)
    return atoms


def save(atoms: Atoms, path) -> None:
    ase.io.write(str(path), atoms)
