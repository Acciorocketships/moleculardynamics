"""The only home for unit conversions. User-facing: K, GPa, eV, Å, fs."""
import numpy as np
from ase import units as _ase

def to_ase_pressure(gpa: float) -> float:
    """GPa -> eV/Å³."""
    return gpa * _ase.GPa

def to_gpa(x):
    """eV/Å³ -> GPa (scalar or array)."""
    return x / _ase.GPa

def pressure_from_stress(stress_voigt: np.ndarray) -> float:
    """Hydrostatic pressure in GPa from ASE voigt stress (eV/Å³).
    ASE sign convention: positive stress = tension, so pressure = -trace/3."""
    return float(to_gpa(-np.mean(np.asarray(stress_voigt)[:3])))

FS = _ase.fs      # 1 fs in ASE time units
KB = _ase.kB      # eV/K
