"""Result types, run directories, provenance. Provenance is cheap now,
impossible to retrofit."""
from __future__ import annotations
import copy
import datetime
import hashlib
import importlib.metadata
import io
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
import ase.io
import numpy as np
from ase import Atoms
from .models import get_spec, model_version

_VERSIONED = ("ase", "numpy", "spglib", "pymatgen", "torch")


def _structure_hash(atoms: Atoms) -> str:
    """Hash structure only (positions, cell, species, pbc), not calculator results."""
    clean = atoms.copy()
    clean.calc = None
    buf = io.StringIO()
    ase.io.write(buf, clean, format="extxyz")
    return hashlib.sha256(buf.getvalue().encode()).hexdigest()[:16]


def _coerce_params(params: dict) -> dict:
    """Recursively coerce params to JSON-serializable types.

    Returns a dict that is always json.dumps-able. Converts numpy scalars
    via .item(), arrays/tuples/lists to JSON lists, dicts recursively with
    keys also coerced, passes JSON-native scalars, falls back to str(v).
    """
    def coerce_key(k):
        """Coerce a dict key to JSON-serializable form."""
        if isinstance(k, (str, int, float, bool, type(None))):
            return k
        if isinstance(k, (np.integer, np.floating)):
            return k.item()
        if isinstance(k, np.bool_):
            return k.item()
        return str(k)

    def coerce_value(v):
        if isinstance(v, (int, float, str, bool, type(None))):
            return v
        if isinstance(v, np.bool_):
            return v.item()
        if isinstance(v, (np.integer, np.floating)):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (tuple, list)):
            return [coerce_value(x) for x in v]
        if isinstance(v, dict):
            return {coerce_key(k): coerce_value(val) for k, val in v.items()}
        return str(v)

    return {coerce_key(k): coerce_value(v) for k, v in params.items()}


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parent.parent
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class Provenance:
    data: dict

    @classmethod
    def collect(cls, atoms: Atoms, *, model: str, params: dict, seed,
                device: str, dtype: str) -> "Provenance":
        versions = {}
        for pkg in _VERSIONED:
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                pass
        spec = get_spec(model)
        return cls(data={
            "input_hash": _structure_hash(atoms),
            "formula": str(atoms.symbols),
            "natoms": len(atoms),
            "model": model,
            "model_version": model_version(model),
            # Spec section 6 requires the checkpoint identifier in
            # provenance. mace-mp's was hardcoded as model="medium" inside
            # its factory and recorded nowhere; models with no pinned
            # checkpoint say so explicitly (models.UNPINNED) rather than
            # leaving the field blank or inventing one.
            "checkpoint": spec.checkpoint,
            "params": _coerce_params(params),
            "seed": seed,
            "device": device,
            # What was ASKED FOR vs what the model actually applies. Only
            # mace-mp threads dtype into its calculator; chgnet, orb-v3 and
            # mattersim accept the parameter and drop it, so echoing the
            # request into "dtype" recorded a precision that was never
            # true of the run (a CHGNet run claimed "float64" regardless).
            "dtype_requested": dtype,
            "dtype": dtype if spec.honors_dtype else
                     f"not controlled by model {model!r} (requested {dtype})",
            "versions": versions,
            "xtal_commit": _git_commit(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "timestamp": datetime.datetime.now().astimezone().isoformat(),
        })

    def to_dict(self) -> dict:
        return copy.deepcopy(self.data)

    def write(self, path) -> None:
        Path(path).write_text(json.dumps(self.data, indent=2))


@dataclass
class RunDir:
    path: Path

    @classmethod
    def create(cls, name: str, base="runs") -> "RunDir":
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        base_path = Path(base)
        path = base_path / f"{name}-{stamp}"
        suffix = 0
        while True:
            try:
                path.mkdir(parents=True, exist_ok=False)
                return cls(path=path)
            except FileExistsError:
                suffix += 1
                path = base_path / f"{name}-{stamp}-{suffix}"

    @property
    def provenance_json(self): return self.path / "provenance.json"
    @property
    def scalars_csv(self): return self.path / "scalars.csv"
    @property
    def frames_traj(self): return self.path / "frames.traj"
    @property
    def events_log(self): return self.path / "events.log"
    @property
    def result_json(self): return self.path / "result.json"
    @property
    def input_extxyz(self): return self.path / "input.extxyz"

    def log_event(self, msg: str) -> None:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        with open(self.events_log, "a") as fh:
            fh.write(f"[{stamp}] {msg}\n")


@dataclass
class RunResult:
    atoms: Atoms
    energy: float
    forces: np.ndarray
    stress_gpa: np.ndarray
    converged: bool
    steps: int
    spacegroup_before: str
    spacegroup_after: str
    provenance: Provenance

    @property
    def ok(self) -> bool:
        return True

    @property
    def cell_parameters(self) -> np.ndarray:
        return self.atoms.cell.cellpar()


@dataclass
class RunFailure:
    guard: str
    step: int
    message: str
    atoms: Atoms
    provenance: Provenance
    run_dir: RunDir | None = None

    @property
    def ok(self) -> bool:
        return False


SCALAR_FIELDS = ("step", "time_fs", "stage", "epot_ev", "ekin_ev", "temp_K",
                 "a", "b", "c", "alpha", "beta", "gamma", "vol_A3",
                 "press_GPa", "com_speed")

# The exact subset of SCALAR_FIELDS that GuardEngine.check_scalars reads.
# Named here (next to SCALAR_FIELDS, the CSV column contract it must stay a
# subset of) so the two callers that build such a row -- dynamics._scalar_row
# and relax() -- share one definition instead of two drifting copies.
GUARD_SCALAR_FIELDS = ("epot_ev", "vol_A3", "com_speed", "alpha", "beta", "gamma")


def guard_scalar_row(atoms, *, com_speed=None) -> dict:
    """Build the fields GuardEngine.check_scalars consumes, from `atoms`.

    Every caller of check_scalars must go through this, so the field names
    stay a single contract: dynamics._scalar_row extends the returned dict
    into a full SCALAR_FIELDS CSV row, relax() passes it straight to
    check_scalars.

    COM speed MUST be |sum of momenta| / total mass, computed with no unit
    conversion of its own -- get_momenta() and get_masses() are already in
    ASE's native (eV, A, amu) unit system, the same system guards.py's
    com_factor * sqrt(KB * T / M_total) threshold is built in. Any extra
    factor here (e.g. dividing by FS) would silently detune the guard.
    `com_speed` may be passed explicitly by a caller that knows the quantity
    is meaningless for it: relax() passes 0.0, because an optimizer has no
    velocities and therefore no COM motion to drift (FIRE's internal
    velocity state is a search heuristic in generalized coordinates, not
    physical momentum, and is not stored on `atoms` at all).
    """
    a, b, c, al, be, ga = atoms.cell.cellpar()
    if com_speed is None:
        p_total = atoms.get_momenta().sum(axis=0)
        com_speed = float(np.linalg.norm(p_total) / atoms.get_masses().sum())
    return {"epot_ev": float(atoms.get_potential_energy()),
            "vol_A3": float(atoms.get_volume()), "com_speed": float(com_speed),
            "a": a, "b": b, "c": c, "alpha": al, "beta": be, "gamma": ga}


_AMU_PER_A3_TO_G_CM3 = 1.66053906660


class Trajectory:
    """Lazy view over a run directory. Frames stay on disk; scalars load once."""
    ok = True

    def __init__(self, run_dir: RunDir):
        self.run_dir = run_dir if isinstance(run_dir, RunDir) else RunDir(Path(run_dir))
        self._scalars = None

    @property
    def scalars(self):
        if self._scalars is None:
            self._scalars = np.genfromtxt(self.run_dir.scalars_csv, delimiter=",",
                                          names=True)
            self._scalars = np.atleast_1d(self._scalars)
        return self._scalars

    @property
    def provenance(self) -> dict:
        return json.loads(self.run_dir.provenance_json.read_text())

    @property
    def summary(self) -> dict:
        if self.run_dir.result_json.exists():
            return json.loads(self.run_dir.result_json.read_text())
        return {"status": "running"}

    @property
    def n_frames(self) -> int:
        with ase.io.Trajectory(self.run_dir.frames_traj) as t:
            return len(t)

    def frames(self):
        with ase.io.Trajectory(self.run_dir.frames_traj) as t:
            for atoms in t:
                yield atoms

    def last_atoms(self) -> Atoms:
        with ase.io.Trajectory(self.run_dir.frames_traj) as t:
            return t[-1]

    def export(self, path) -> None:
        ase.io.write(str(path), list(self.frames()), format="extxyz")

    # -- statistics (production only, then drop equilibration fraction) -----
    def _production(self, equilibration: float):
        s = self.scalars
        prod = s[s["stage"] == 1]
        skip = int(len(prod) * equilibration)
        return prod[skip:]

    def _stat(self, field: str, equilibration: float):
        from .analysis.lattice import block_average
        return block_average(self._production(equilibration)[field])

    def lattice_parameters(self, equilibration: float = 0.2):
        from .analysis.lattice import cellpar_stats
        p = self._production(equilibration)
        cellpars = np.column_stack([p[n] for n in
                                    ("a", "b", "c", "alpha", "beta", "gamma")])
        return cellpar_stats(cellpars)

    def energy(self, equilibration: float = 0.2):
        return self._stat("epot_ev", equilibration)

    def temperature(self, equilibration: float = 0.2):
        return self._stat("temp_K", equilibration)

    def volume(self, equilibration: float = 0.2):
        return self._stat("vol_A3", equilibration)

    def density(self, equilibration: float = 0.2):
        mass_amu = self.last_atoms().get_masses().sum()
        v_mean, v_err = self.volume(equilibration)
        rho = mass_amu / v_mean * _AMU_PER_A3_TO_G_CM3
        return rho, rho * v_err / v_mean
