"""Physicality guards. MLIPs fail by returning plausible garbage, not by
raising — guards are the primary correctness mechanism."""
from __future__ import annotations
from dataclasses import dataclass, field, fields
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


# Every guard name this module can emit. Single source of truth for the
# names, so provenance can record an effective mode for each one (a run
# with every guard disabled must not serialise identically to a fully
# armed one) rather than only the sparse dict of user overrides.
GUARD_NAMES = ("volume_drift", "close_contact", "energy", "force",
               "com_drift", "min_image", "skew", "coordination")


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
    #: Absolute tolerance (Å) added to the covalent-radius sum for the
    #: COORDINATION guard specifically. A multiplicative factor systematically
    #: over-rewards larger-radius elements: 1.25x gives Cu-C a 0.650 Å window
    #: against Cu-O's 0.525 Å, even though a real Cu-C bond (~1.95 Å) is no
    #: longer than Cu-O. Chelate ring carbons are geometrically forced
    #: 2.75-2.85 Å from the metal and can cross that wider window on thermal
    #: motion. Measured 2026-08-26: mattersim+D3 on Cu(acac)2 tripped
    #: `coordination 4 -> 5` on a ring carbon at 2.576 Å -- 0.024 Å inside the
    #: 2.600 Å multiplicative cutoff -- while all four donor oxygens sat
    #: unchanged at 1.88-1.99 Å. An additive tolerance gives Cu-C 2.530 Å
    #: (excludes the ring carbon) and Cu-O 2.430 Å (keeps every donor), with
    #: >= 0.38 Å of margin on every real metal-ligand bond checked.
    #: coordination_factor is retained for structure._check_hydrogens, whose
    #: C-C/C-H criterion the multiplicative form suits fine.
    coordination_tolerance: float = 0.45
    # Fractional change in any single cell VECTOR LENGTH vs the post-warmup
    # reference. Distinct from volume_drift: a cell where one axis grows while
    # another shrinks holds V/V0 near 1.0 and passes the volumetric check
    # entirely, and if the angles stay moderate it passes `skew` too.
    #
    # Measured 2026-08-26 on Cu(acac)2 at 190 K, three independent universal
    # MLIPs, all with D3, all completing with EVERY guard silent:
    #   MACE-MP    b +11.5%   beta -5.6 deg   V +5.1%
    #   orb-v3     b  +8.5%   beta -1.1 deg   V +0.8%
    #   mattersim  b  +7.0%                   V -3.1%
    # Every one produced a confidently wrong cell. This is the check that
    # catches them.
    #
    # 0.05 is chosen to discriminate, not fitted: the runs that were CORRECT
    # stay well inside it (MgO 0.14% axis fluctuation at 297 K, urea+D3 +1.8%),
    # while every failure above exceeds it. A sustained 5% change in one axis
    # at roughly constant volume is a structural change, not thermal
    # fluctuation.
    cell_shape: float = 0.05
    modes: dict = field(default_factory=dict)  # guard -> fail|warn|off
    # Placed AFTER `modes` deliberately (review round 2, MINOR 6):
    # GuardConfig is a public export and nothing in-repo constructs it
    # positionally, but an external positional caller written against the
    # pre-existing field order would otherwise have their `modes` argument
    # silently rebound to this field instead.
    coordination_persistence: int = 2   # consecutive check_frame calls a
                                         # coordination change must survive
                                         # before it is reported

    def __post_init__(self):
        # Review round 2, MINOR 7: <= 0 used to silently behave like 1 (the
        # persistence loop's `streak >= persistence` comparison is trivially
        # true for a non-positive threshold the moment a single atom is
        # ever observed as changed) -- not a crash, just a confusing,
        # undocumented "persistence is effectively off" footgun. Reject it
        # loudly instead.
        if self.coordination_persistence < 1:
            raise ValueError(
                "coordination_persistence must be >= 1 (got "
                f"{self.coordination_persistence}); it counts consecutive "
                "check_frame observations, so anything less than 1 has no "
                "well-defined meaning.")

    def mode_of(self, guard: str) -> str:
        """Effective mode for `guard`: "fail" | "warn" | "off".

        `modes` holds only the caller's overrides, so the default rule
        (skew is warn-only per spec section 9's table, everything else
        fails) lives here rather than being re-derived at each use site.
        """
        return self.modes.get(guard, "warn" if guard == "skew" else "fail")

    def to_provenance(self) -> dict:
        """The EFFECTIVE configuration, for the provenance record.

        Not a repr and not the raw `modes` override dict: a reader has to
        be able to tell exactly which guards were armed and at what
        values, which means every threshold by name plus a resolved mode
        for every guard in GUARD_NAMES -- including the ones the caller
        never mentioned. Two runs differing only in guard configuration
        used to produce byte-identical provenance records, so a fully
        guarded run and a completely unguarded one were indistinguishable
        after the fact.

        All values are JSON-native (floats, ints, strings), so this
        survives results._coerce_params unchanged and stays json.dumps-able.
        """
        thresholds = {f.name: getattr(self, f.name) for f in fields(self)
                      if f.name != "modes"}
        out = {"thresholds": thresholds,
               "modes": {name: self.mode_of(name) for name in GUARD_NAMES}}
        # Keys that match no real guard have no effect whatsoever; record
        # them separately rather than letting them sit in `modes` looking
        # like they did something.
        ignored = {k: v for k, v in self.modes.items() if k not in GUARD_NAMES}
        if ignored:
            out["modes_ignored"] = ignored
        return out


class GuardEngine:
    def __init__(self, config: GuardConfig, *, cutoff: float,
                 temperature_K: float, atoms0: Atoms):
        bad = {g: m for g, m in (config.modes or {}).items()
               if m not in self.VALID_MODES}
        if bad:
            raise ValueError(
                f"unknown guard mode(s) {bad}; valid modes are "
                f"{list(self.VALID_MODES)}. A typo here used to fall through "
                f"to 'fail' silently, doing the opposite of a requested 'off'.")
        self.cfg = config
        self.cutoff = cutoff
        self.warnings: list[str] = []
        m_total = atoms0.get_masses().sum()
        self._com_limit = config.com_factor * np.sqrt(KB * max(temperature_K, 1.0) / m_total)
        self._v0: Optional[float] = None
        self._cell0: Optional[np.ndarray] = None
        # The per-step energy-JUMP half of the "energy" guard is opt-in and
        # off until a caller explicitly arms it; the NaN/inf half is always
        # on. Reasons, one per caller:
        #
        #   md()    arms it at the start of PRODUCTION only. Spec section 9
        #           scopes the |dE| > 0.05 eV/atom trip to production, and
        #           Langevin warmup's stochastic kicks are not the fixed-
        #           timestep conservative dynamics the threshold describes.
        #           (This used to be inferred from `_v0 is not None`, which
        #           happened to become true at exactly the same moment --
        #           an accidental coupling that broke the instant relax()
        #           needed a volume reference WITHOUT the jump guard.)
        #
        #   relax() never arms it. An optimizer's energy changes
        #           monotonically and by design, and its early steps are
        #           the largest ones it will ever take; measured on a
        #           108-atom EMT Cu cell with no close contacts, an
        #           ordinary +10% strained start exceeds 0.05 eV/atom on 2
        #           of 9 guard checks (max 0.058) and a 0.15 A rattle
        #           exceeds it per-STEP (max 0.060 eV/atom). Arming it
        #           there would reject correct relaxations. See
        #           tests/test_relax.py::test_relax_does_not_false_trip_
        #           energy_jump_on_a_normal_relaxation.
        self._energy_jump_armed = False
        self._last_epot: Optional[float] = None
        self._natoms = len(atoms0)
        self._ref_coord = self._coordination(atoms0)
        self._coord_streak: dict[int, int] = {}
        # Tracks the `step` argument of the most recent check_frame call
        # that evaluated coordination, so a repeated check of the identical
        # step (relax()'s and md()'s own mandatory final check colliding
        # with the last periodic/sampled check when convergence or the
        # last production step lands exactly on a guard_interval/
        # sample_interval boundary) cannot double-count one real
        # observation as two. See check_frame's coordination block.
        self._last_coord_step: Optional[int] = None

    # -- helpers ------------------------------------------------------------
    #: The only mode strings a guard accepts. Anything else used to be
    #: silently treated as "fail" -- safe, but it meant a typo like
    #: modes={"com_drift": "of"} quietly did the opposite of what was asked.
    VALID_MODES = ("fail", "warn", "off")

    def _mode(self, guard: str) -> str:
        return self.cfg.mode_of(guard)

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

        Consequence (review round 2, MINOR 5 -- this was previously written
        down only in a test docstring, which itself overclaimed it): a
        pure-metal system has no non-metal atoms to count as ligands at
        all, so EVERY metal atom's returned coordination is always exactly
        0, regardless of how its metal-metal neighbours move, appear, or
        disappear -- this guard is structurally inert to that class of
        change. It is NOT inert to a metal atom itself disappearing from
        `atoms` entirely (deletion): check_frame's `current is None`
        branch below still treats that as a distinct, still-fully-detected
        change like any other, via the same persistence gate. Real
        structural destruction among a pure-metal system's surviving atoms
        (fusion, a cell collapse) is caught by the close_contact and
        volume_drift guards instead -- this one was never the right tool
        for that and deliberately stays out of the way.
        """
        metals = self._metal_indices(atoms)
        if not metals:
            return {}
        is_metal = np.array([s in METALS for s in atoms.get_chemical_symbols()])
        # Additive, not multiplicative -- see GuardConfig.coordination_tolerance.
        # ase.neighborlist sums the per-atom values, so half the
        # tolerance each gives (r_i + r_j) + tolerance for the pair.
        cutoffs = (covalent_radii[atoms.numbers]
                   + 0.5 * self.cfg.coordination_tolerance)
        ii, jj = neighbor_list("ij", atoms, cutoffs)
        ligand_bond = is_metal[ii] & ~is_metal[jj]      # metal <-> non-metal only
        counts = np.bincount(ii[ligand_bond], minlength=len(atoms))
        return {i: int(counts[i]) for i in metals}

    def set_cell_reference(self, abc) -> None:
        """Arm the cell-shape guard against these axis lengths.

        Deliberately separate from set_volume_reference and armed only by
        md(): a relaxation is *supposed* to change cell shape, so this guard
        would fire on correct behaviour there. Same reasoning as the
        energy-jump guard being unarmed during relax.
        """
        self._cell0 = np.asarray(abc, dtype=float)[:3].copy()

    def set_volume_reference(self, v0: float) -> None:
        """Arm the volume-drift guard against `v0`. Until this is called
        the guard cannot fire at all (there is nothing to drift from), so
        every operation that runs check_scalars must call it -- relax()
        with the volume of the structure it was handed, md() with the
        post-warmup volume (spec section 9: "V0 = post-warmup")."""
        self._v0 = v0

    def arm_energy_jump(self) -> None:
        """Turn on the per-step energy-JUMP check (see _energy_jump_armed).
        Deliberately separate from set_volume_reference: relax() needs a
        volume reference WITHOUT the jump check."""
        self._energy_jump_armed = True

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
            if self._last_epot is not None and self._energy_jump_armed:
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

        if self._cell0 is not None:
            now = np.array([row["a"], row["b"], row["c"]], dtype=float)
            frac = np.abs(now / self._cell0 - 1.0)
            k = int(np.argmax(frac))
            if frac[k] > self.cfg.cell_shape:
                trip = self._emit(
                    "cell_shape", step,
                    f"cell vector {'abc'[k]} changed by {frac[k]*100:.1f}% "
                    f"({self._cell0[k]:.4f} -> {now[k]:.4f} Å) vs the "
                    f"post-warmup reference; volume alone would not show this")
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

    def check_frame(self, step: int, atoms: Atoms, *,
                    coordination_persistence: Optional[int] = None) -> Optional[GuardTrip]:
        """`coordination_persistence`, if given, OVERRIDES self.cfg.
        coordination_persistence for this call's coordination check only
        (every other check in this method is unaffected). relax() and
        md() each pass 1 here on their own mandatory, unconditional final
        check of the structure they are about to report: persistence
        exists to filter transient flicker across FUTURE observations, but
        there is no future observation coming after a "final" check by
        definition, so a genuine change visible only in that last geometry
        must be reported immediately rather than silently dropped for lack
        of a second sample that will never arrive (review round 2,
        Important 1 / Important 2).
        """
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
            persistence = (self.cfg.coordination_persistence
                          if coordination_persistence is None
                          else coordination_persistence)
            # Key the streak on the STEP NUMBER, not merely "a call
            # happened": relax() and md() each guarantee one extra,
            # unconditional check of their true final geometry, and that
            # final check can legitimately coincide -- same step, same
            # Atoms -- with the last periodic in-run/sampled check when
            # convergence (or the last production step) lands exactly on a
            # guard_interval/sample_interval boundary. Without this guard,
            # that single real observation would get counted TWICE,
            # artificially satisfying coordination_persistence with only
            # one genuinely distinct frame (verified: two check_frame(20,
            # moved) calls on one never-advanced Atoms used to go
            # None -> GuardTrip under persistence=2, purely from being
            # asked about the identical frame twice).
            repeat_step = (step == self._last_coord_step)
            for i, n0 in self._ref_coord.items():
                current = now.get(i)
                changed = current != n0
                if changed:
                    if not repeat_step:
                        self._coord_streak[i] = self._coord_streak.get(i, 0) + 1
                    # else: this exact step was already counted for atom i
                    # (by this same call, on an earlier iteration is
                    # impossible -- each atom appears once per call -- or
                    # by a previous call at this identical step number);
                    # leave the streak as it stood, don't count it twice.
                else:
                    self._coord_streak[i] = 0
                if changed and self._coord_streak.get(i, 0) >= persistence:
                    if current is None:
                        msg = f"metal atom {i} missing"
                    else:
                        msg = f"metal atom {i} coordination {n0} -> {current}"
                    trip = self._emit("coordination", step, msg)
                    if trip:
                        # NOTE: this early return skips streak bookkeeping
                        # (and last-step bookkeeping below) for any metal
                        # atoms later in _ref_coord's iteration order.
                        # Harmless in practice: a fail-mode trip ends the
                        # run immediately via _GuardStop (see md()/relax()),
                        # so there is no future call for a stale streak to
                        # corrupt. In warn/off mode _emit returns None
                        # here, so the loop simply continues and every
                        # atom's bookkeeping still runs this call.
                        return trip
            self._last_coord_step = step
        return None

    def check_final(self, step: int, atoms: Atoms) -> Optional[GuardTrip]:
        """The one mandatory, unconditional check relax() and md() each
        make on the exact structure/geometry they are about to report,
        regardless of guard_interval/sample_interval cadence (review
        round 2, Important 1 / Important 2 -- factored out of both call
        sites' near-duplicate logic per round 2 review feedback).

        Equivalent to check_frame(step, atoms, coordination_persistence=1):
        persistence exists to filter transient flicker across FUTURE
        check_frame calls, and there is no future call coming after a
        "final" check by definition, so a genuine coordination change
        visible only in this last geometry must be reported immediately
        rather than silently dropped for lack of a second observation that
        will never arrive. This is also safe against the step-keyed
        double-count check_frame itself guards against (see its docstring
        and the `_last_coord_step` bookkeeping above): whether this call's
        step coincides with the last periodic/sampled check's step or not,
        a single genuinely-changed observation with persistence=1 trips
        either way.

        Callers that persist frames to disk (currently only md(), via
        `_Logger`; relax() has no trajectory) are responsible for writing
        the offending frame themselves when this returns a trip -- this
        method only inspects, it has no notion of a run directory.
        """
        return self.check_frame(step, atoms, coordination_persistence=1)
