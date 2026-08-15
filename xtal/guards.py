"""Physicality guards. MLIPs fail by returning plausible garbage, not by
raising — guards are the primary correctness mechanism."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import NamedTuple, Optional
import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list
from .structure import perpendicular_widths
from .units import KB

METALS = frozenset("""
Li Na K Rb Cs Be Mg Ca Sr Ba Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh
Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg Al Ga In Sn Tl Pb Bi La Ce Pr Nd Sm Eu Gd
Tb Dy Ho Er Tm Yb Lu
""".split())


class GuardTrip(NamedTuple):
    guard: str
    step: int
    message: str


@dataclass
class GuardConfig:
    volume_drift: float = 0.25          # |V/V0 - 1|
    contact_factor: float = 0.7         # x sum covalent radii
    energy_jump: float = 0.05           # eV/atom per step (production)
    force_max: float = 50.0             # eV/Å
    com_factor: float = 10.0            # x sqrt(kB T / M_total)
    min_width_margin: float = 0.5       # Å on top of 2*cutoff
    skew_low: float = 40.0              # degrees
    skew_high: float = 140.0
    coordination_factor: float = 1.25   # x sum covalent radii = bonded
    coordination_persistence: int = 2   # consecutive check_frame calls a
                                         # coordination change must survive
                                         # before it is reported
    modes: dict = field(default_factory=dict)  # guard -> fail|warn|off


class GuardEngine:
    def __init__(self, config: GuardConfig, *, cutoff: float,
                 temperature_K: float, atoms0: Atoms):
        self.cfg = config
        self.cutoff = cutoff
        self.warnings: list[str] = []
        m_total = atoms0.get_masses().sum()
        self._com_limit = config.com_factor * np.sqrt(KB * max(temperature_K, 1.0) / m_total)
        self._v0: Optional[float] = None
        self._last_epot: Optional[float] = None
        self._natoms = len(atoms0)
        self._ref_coord = self._coordination(atoms0)
        self._coord_streak: dict[int, int] = {}

    # -- helpers ------------------------------------------------------------
    def _mode(self, guard: str) -> str:
        default = "warn" if guard == "skew" else "fail"
        return self.cfg.modes.get(guard, default)

    def _emit(self, guard: str, step: int, message: str) -> Optional[GuardTrip]:
        mode = self._mode(guard)
        if mode == "off":
            return None
        if mode == "warn":
            self.warnings.append(f"step {step} [{guard}] {message}")
            return None
        return GuardTrip(guard, step, message)

    def _metal_indices(self, atoms: Atoms) -> list[int]:
        return [i for i, s in enumerate(atoms.get_chemical_symbols()) if s in METALS]

    def _coordination(self, atoms: Atoms) -> dict[int, int]:
        """Per-atom bonded LIGAND (non-metal) neighbour counts for metal
        atoms. Metal-metal contacts are deliberately excluded.

        In close-packed metals (bulk Cu, Zr6 oxo MOF SBUs, Cu paddlewheels)
        the second metal-metal coordination shell sits only a few
        hundredths of an Angstrom beyond coordination_factor*(r_i+r_j) --
        well within ordinary thermal pair-distance fluctuation (2-3 sigma
        for bulk fcc Cu at 300 K) -- so a metal-metal bond count flickers
        across that cutoff on most MD steps. Metal-ligand (metal<->
        non-metal) bonds in this project's target chemistry -- coordination
        compounds and MOFs -- do not have this problem: measured on cuprite
        (Cu2O), the Cu-O bond sits ~10 sigma inside its cutoff with the next
        Cu-O shell over an Angstrom beyond it, while the *Cu-Cu* contact is
        the one sitting in the same near-degenerate flicker geometry as bulk
        Cu (3.019 Å, only 0.28 Å inside the 3.30 Å Cu-Cu cutoff) -- counting
        it is exactly what made the old implementation report Cu
        coordination 14 instead of 2 there. Restricting the count to
        metal<->non-metal pairs removes the flicker source while leaving
        genuine ligand loss/gain fully detectable.

        Must use ase.neighborlist.neighbor_list, not
        atoms.get_all_distances(mic=True). The latter returns a single
        nearest-image distance per atom PAIR (an N x N matrix), so it can
        report at most one bond per atom index no matter how many
        symmetry-equivalent periodic images of a neighbour lie within
        bonding range — coordination would be silently capped at
        N_atoms_in_cell - 1. This is the same bug already found and fixed in
        xtal/structure.py::_check_hydrogens (primitive-cell diamond counted
        1 neighbour instead of 4). neighbor_list enumerates every
        periodic-image bond, giving the true coordination number.

        Bond criterion: d_ij < coordination_factor * (r_i + r_j), matching
        ASE's per-atom cutoff combination cutoff[i] + cutoff[j].
        """
        metals = self._metal_indices(atoms)
        if not metals:
            return {}
        is_metal = np.array([s in METALS for s in atoms.get_chemical_symbols()])
        cutoffs = self.cfg.coordination_factor * covalent_radii[atoms.numbers]
        ii, jj = neighbor_list("ij", atoms, cutoffs)
        ligand_bond = is_metal[ii] & ~is_metal[jj]      # metal <-> non-metal only
        counts = np.bincount(ii[ligand_bond], minlength=len(atoms))
        return {i: int(counts[i]) for i in metals}

    def set_volume_reference(self, v0: float) -> None:
        self._v0 = v0

    # -- checks -------------------------------------------------------------
    def check_scalars(self, step: int, row: dict) -> Optional[GuardTrip]:
        # Every branch below must follow check_frame's pattern: only
        # short-circuit when _emit actually returns a GuardTrip. _emit
        # returns None for both "warn" and "off" modes, so an unconditional
        # `return self._emit(...)` would let an earlier warn/off guard
        # silently swallow every later fail-mode guard for this step —
        # exactly the false confidence guards exist to prevent.
        epot = row["epot_ev"]
        if not np.isfinite(epot):
            trip = self._emit("energy", step, f"non-finite energy {epot}")
            if trip:
                return trip
            # epot is not a usable number either way; leave _last_epot at
            # its previous valid value and skip the jump check below.
        else:
            jump_trip = None
            if self._last_epot is not None and self._v0 is not None:
                jump = abs(epot - self._last_epot) / self._natoms
                if jump > self.cfg.energy_jump:
                    jump_trip = self._emit("energy", step,
                                           f"|dE| {jump:.3f} eV/atom in one step")
            # _last_epot is updated exactly once here, regardless of
            # whether the jump guard tripped, warned, or was off.
            self._last_epot = epot
            if jump_trip:
                return jump_trip

        if self._v0 is not None:
            drift = abs(row["vol_A3"] / self._v0 - 1.0)
            if drift > self.cfg.volume_drift:
                trip = self._emit("volume_drift", step,
                                  f"|V/V0 - 1| = {drift:.2f} > {self.cfg.volume_drift}")
                if trip:
                    return trip

        if row["com_speed"] > self._com_limit:
            trip = self._emit("com_drift", step,
                              f"COM speed {row['com_speed']:.2e} > {self._com_limit:.2e}")
            if trip:
                return trip

        for name in ("alpha", "beta", "gamma"):
            ang = row[name]
            if not (self.cfg.skew_low <= ang <= self.cfg.skew_high):
                trip = self._emit("skew", step, f"cell angle {name}={ang:.1f} deg")
                if trip:
                    return trip
        return None

    def check_frame(self, step: int, atoms: Atoms) -> Optional[GuardTrip]:
        widths = perpendicular_widths(atoms.cell[:])
        need = 2 * self.cutoff + self.cfg.min_width_margin
        if widths.min() < need:
            trip = self._emit("min_image", step,
                              f"min width {widths.min():.2f} Å < {need:.2f} Å")
            if trip:
                return trip

        # CLOSE-CONTACT: nearest-image distance per pair is exactly what's
        # wanted here (unlike coordination counting above), so
        # get_all_distances(mic=True) is correct as written.
        d = atoms.get_all_distances(mic=True)
        radii = covalent_radii[atoms.numbers]
        limit = self.cfg.contact_factor * np.add.outer(radii, radii)
        np.fill_diagonal(d, np.inf)
        if (d < limit).any():
            i, j = np.unravel_index(np.argmin(d / limit), d.shape)
            trip = self._emit("close_contact", step,
                              f"atoms {i}-{j} at {d[i, j]:.2f} Å "
                              f"(< {self.cfg.contact_factor} x covalent)")
            if trip:
                return trip

        if atoms.calc is not None and "forces" in getattr(atoms.calc, "results", {}):
            fmax = float(np.abs(atoms.calc.results["forces"]).max())
            if fmax > self.cfg.force_max:
                trip = self._emit("force", step, f"max |F| {fmax:.1f} eV/Å")
                if trip:
                    return trip

        if self._ref_coord:
            now = self._coordination(atoms)
            for i, n0 in self._ref_coord.items():
                current = now.get(i)
                changed = current != n0
                # A change must survive coordination_persistence CONSECUTIVE
                # check_frame calls before it is reported. Physically: a
                # genuine ligand dissociation is permanent and keeps
                # incrementing this streak every call, while a thermal
                # flicker reverts and resets it to 0 on the very next call
                # that matches the reference again. This is what lets the
                # guard stay armed on metal-ligand bonding (real, sustained
                # changes still trip) while ignoring the sub-cutoff flicker
                # inherent to close-packed metal-metal contacts.
                self._coord_streak[i] = self._coord_streak.get(i, 0) + 1 if changed else 0
                if changed and self._coord_streak[i] >= self.cfg.coordination_persistence:
                    if current is None:
                        msg = f"metal atom {i} missing"
                    else:
                        msg = f"metal atom {i} coordination {n0} -> {current}"
                    trip = self._emit("coordination", step, msg)
                    if trip:
                        return trip
        return None
