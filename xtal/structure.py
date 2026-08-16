"""Structure loading, normalization, and cell mathematics."""
from __future__ import annotations
import numpy as np
from ase import Atoms
from ase.constraints import FixCom
from ase.geometry import cellpar_to_cell


def without_fixcom(atoms: Atoms) -> Atoms:
    """Return a copy of atoms with any ase.constraints.FixCom instances
    removed, leaving every other constraint (FixAtoms, FixSymmetry, ...)
    untouched -- filtered by type, never a blanket clear.

    FixCom is xtal.dynamics.md()'s own internal mechanism for holding the
    center of mass exactly stationary once Stationary() has zeroed it; it
    is not meant to be user-visible state. Atoms.copy() deep-copies
    constraints, and ASE's trajectory/extxyz formats round-trip them too,
    so without stripping it explicitly at the right boundaries, an active
    FixCom silently survives into every value handed back to a caller
    (Trajectory.last_atoms(), RunFailure.atoms, a run's persisted frames)
    and into any later call that structure flows into (a chained md(), a
    relax()). That is not cosmetic: a stale FixCom routes any later
    atoms.set_velocities(...) through its adjust_momenta, silently
    annihilating a caller-supplied COM velocity before md() -- or the
    com_drift guard -- is even entered.
    """
    out = atoms.copy()
    kept = [c for c in out.constraints if not isinstance(c, FixCom)]
    out.set_constraint(kept)
    return out


def standard_cell(atoms: Atoms) -> Atoms:
    """Rotate to ASE standard orientation (lower-triangular rows: a along x,
    b in the xy-plane) via exact cellpar reconstruction. Wraps coords into cell.

    This is a pure rotation of the whole system -- cellpar_to_cell preserves
    lengths and angles exactly, so the new cell is the old cell rotated by
    some R, and every Cartesian vector attached to an atom must rotate by
    that same R, not just positions. Velocities are exactly such a vector:
    skip them and a structure carrying velocities (a warm-restart frame, a
    chained run) comes out with positions consistent with the new
    orientation but a velocity field still pointing along the old axes.
    Recomputed via the same fractional-coordinate re-basing already used for
    positions -- express the Cartesian velocity in the old cell's
    fractional basis, then re-expand it in the new cell's fractional basis;
    for a pure rotation this reproduces exactly the same R the position
    went through, with no need to construct R explicitly. npt_flip, in this
    module, follows the same principle (transform momenta/velocities
    consistently with positions, only if present) for its own simpler
    axis-permutation transform.
    """
    out = atoms.copy()
    old_cell = atoms.cell[:]
    scaled = atoms.get_scaled_positions(wrap=False)
    new_cell = cellpar_to_cell(atoms.cell.cellpar())
    out.set_cell(new_cell)
    out.set_scaled_positions(scaled % 1.0)
    out.pbc = True
    if 'momenta' in atoms.arrays:
        v_scaled = atoms.get_velocities() @ np.linalg.inv(old_cell)
        out.set_velocities(v_scaled @ new_cell)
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
from ase.neighborlist import neighbor_list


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
    """Grow `atoms` to the smallest supercell satisfying the minimum-image
    criterion, or (auto=False) raise CellTooSmallError describing what
    would be needed.

    When a supercell IS built, the repetition is recorded in
    `atoms.info["supercell_reps"]`. That is not bookkeeping for its own
    sake: anything comparing the loaded cell against a deposited
    experimental cell has to divide by it first, or it reports the
    supercell's own multiple of the lattice constant as error. The
    validation harness did exactly that -- every COD entry would have
    scored ~200% cell error (mgo loads as 3x3x3, 12.636 A, against a
    deposited 4.212 A) -- and nothing recorded the factor needed to undo
    it. Entries that need no expansion carry no key; read it as
    `atoms.info.get("supercell_reps", (1, 1, 1))`.
    """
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
    out = make_supercell(atoms, reps)
    prior = tuple(atoms.info.get("supercell_reps", (1, 1, 1)))
    # Compose rather than overwrite: a caller may legitimately expand twice
    # (load() with a cutoff, then a further explicit expansion).
    out.info["supercell_reps"] = tuple(p * r for p, r in zip(prior, reps))
    return out


def _check_hydrogens(atoms: Atoms) -> None:
    """Flag structures that are missing hydrogens the chemistry requires.

    Testing "carbon present, hydrogen absent" is too blunt: diamond (4
    covalent neighbours), graphite, and carbonate carbon (3 neighbours) are
    all legitimate hydrogen-free carbon environments — that naive test would
    refuse diamond, graphite, SiC, and carbonates. A methyl or aromatic
    carbon that has had its hydrogens stripped by an X-ray refinement instead
    drops to 1-2 neighbours with none of them hydrogen. A legitimate sp
    carbon (e.g. a terminal alkyne C bonded to one C and one H) also has only
    2 neighbours but keeps its hydrogen, so it must not be flagged. Hence:
    flag under-coordination only when no neighbour is hydrogen.

    Coordination MUST be counted with a periodic-image-aware neighbour list
    (ase.neighborlist.neighbor_list), not atoms.get_all_distances(mic=True).
    The latter returns a single nearest-image distance per atom PAIR, so it
    can report at most one bond per atom index — coordination is silently
    capped at N_atoms_in_cell - 1. A 2-atom primitive diamond cell (a=2.522
    Å, 60 degree rhombohedral) has true coordination 4 per atom via distinct
    periodic images of the same neighbour, but get_all_distances(mic=True)
    would show only 1, falsely flagging legitimate diamond (and SiC) in
    their standard primitive-cell form. neighbor_list enumerates every
    periodic-image bond, so it reports the correct 4.

    Bond criterion: d_ij < 1.25 * (covalent_radii[Z_i] + covalent_radii[Z_j]).
    The 1.25 factor is shared with a later task's coordination guard — keep
    them in sync.
    """
    symbols = atoms.get_chemical_symbols()
    c_idx = [i for i, s in enumerate(symbols) if s == "C"]
    if c_idx:
        cutoffs = 1.25 * covalent_radii[atoms.numbers]
        ii, jj = neighbor_list("ij", atoms, cutoffs)
        under_coordinated = []
        for i in c_idx:
            neighbours = jj[ii == i]
            has_h = any(symbols[j] == "H" for j in neighbours)
            n = len(neighbours)
            if n <= 2 and not has_h:
                under_coordinated.append((i, n))
        if under_coordinated:
            detail = ", ".join(f"atom {i} has {n} neighbour(s)"
                               for i, n in under_coordinated)
            raise MissingHydrogenError(
                "carbon atom(s) under-coordinated for a hydrogen-free structure "
                "(diamond C has 4 neighbours, graphite/carbonate C has 3; <=2 "
                "neighbours with none of them hydrogen suggests stripped "
                f"hydrogens): {detail}. Repairing H is out of scope; fix the "
                "input.")
    # Suspicious X-H geometry warning: unchanged, still uses the single
    # nearest-image distance per H atom (that path only needs the nearest
    # neighbour, which get_all_distances(mic=True) reports correctly).
    h_idx = [i for i, s in enumerate(symbols) if s == "H"]
    if h_idx:
        d = atoms.get_all_distances(mic=True)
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
