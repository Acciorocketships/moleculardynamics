"""Result types, run directories, provenance. Provenance is cheap now,
impossible to retrofit."""
from __future__ import annotations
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
from .models import model_version

_VERSIONED = ("ase", "numpy", "spglib", "pymatgen", "torch")


def _structure_hash(atoms: Atoms) -> str:
    buf = io.StringIO()
    ase.io.write(buf, atoms, format="extxyz")
    return hashlib.sha256(buf.getvalue().encode()).hexdigest()[:16]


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
        return cls(data={
            "input_hash": _structure_hash(atoms),
            "formula": str(atoms.symbols),
            "natoms": len(atoms),
            "model": model,
            "model_version": model_version(model),
            "params": {k: (v if isinstance(v, (int, float, str, bool, type(None)))
                           else str(v)) for k, v in params.items()},
            "seed": seed,
            "device": device,
            "dtype": dtype,
            "versions": versions,
            "xtal_commit": _git_commit(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "timestamp": datetime.datetime.now().astimezone().isoformat(),
        })

    def to_dict(self) -> dict:
        return dict(self.data)

    def write(self, path) -> None:
        Path(path).write_text(json.dumps(self.data, indent=2))


@dataclass
class RunDir:
    path: Path

    @classmethod
    def create(cls, name: str, base="runs") -> "RunDir":
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        path = Path(base) / f"{name}-{stamp}"
        path.mkdir(parents=True, exist_ok=False)
        return cls(path=path)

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
    ok: bool = field(default=True, init=False)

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
    ok: bool = field(default=False, init=False)
