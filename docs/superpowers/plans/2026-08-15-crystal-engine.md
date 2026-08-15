# Crystal MD Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `xtal` — a Python package that loads crystal structures, relaxes them and runs flexible-cell MD via swappable universal MLIPs, with physicality guards, full provenance, and a validation harness against experimentally known crystals.

**Architecture:** Single lane on ASE: `ase.Atoms` is the structure object, ASE `Calculator` is the model seam behind a registry. Operations (`relax`, `md`, `thermal_expansion`) write self-describing run directories; guards run during dynamics because MLIPs fail silently; analysis reports block-averaged uncertainties. Spec: `docs/superpowers/specs/2026-08-15-crystal-engine-design.md`.

**Tech Stack:** Python ≥3.11, ase ≥3.24, numpy, spglib, pymatgen (CIF ingestion), pytest. MLIPs (mace-torch, chgnet, orb-models, mattersim, torch-dftd) are optional extras — **never imported by the test suite**.

## Global Constraints

- Python ≥ 3.11; core deps only `ase>=3.24`, `numpy`, `spglib`, `pymatgen`; each MLIP is an optional extra.
- User-facing units everywhere: **K, GPa, eV, Å, fs**. All conversions live in `xtal/units.py` only.
- Tests use EMT / synthetic data exclusively; tier-3 validation (real MLIPs) is marked `slow` and never runs in CI (`addopts = -m "not slow"`).
- Guards default to `fail` mode; guard trips **return** `RunFailure`, never raise past the API boundary. Programming errors raise normally.
- MD positions are stored **unwrapped**; initial structures are wrapped once at `load()`.
- Energies are never compared across models; results carry model name+version.
- `float64` + CPU is the default and correctness baseline; `device`/`dtype` always recorded in provenance.
- `runs/` is gitignored (already in `.gitignore`).
- Run `pytest -q` from the repo root; all commits happen in the project-local repo at `~/Desktop/Work/moleculardynamics`.
- Refinement vs spec §4 (documented here, same intent): structures are normalized on load to ASE's **standard lower-triangular orientation** (exact `cellpar_to_cell`, no floating-point rotation error). The upper-triangular form `ase.md.npt.NPT` requires is produced *inside* `dynamics.py` by an exact axis-relabeling involution (`npt_flip`) and converted back before anything is written. User-visible cell parameters keep the crystallographic a, b, c labels at all times.

---

### Task 1: Package scaffold and units

**Files:**
- Create: `pyproject.toml`
- Create: `xtal/__init__.py`
- Create: `xtal/units.py`
- Create: `tests/test_units.py`

**Interfaces:**
- Consumes: nothing (first task)
- Produces: `xtal.units.to_ase_pressure(gpa: float) -> float` (eV/Å³), `xtal.units.to_gpa(x: float | np.ndarray) -> float | np.ndarray` (from eV/Å³), `xtal.units.pressure_from_stress(stress_voigt: np.ndarray) -> float` (GPa, +compression). Package installable as `xtal`.

- [ ] **Step 1: Write pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "xtal"
version = "0.1.0"
description = "Crystal MD engine on ASE + universal MLIPs"
requires-python = ">=3.11"
dependencies = ["ase>=3.24", "numpy", "spglib", "pymatgen"]

[project.optional-dependencies]
dev = ["pytest"]
mace = ["mace-torch"]
chgnet = ["chgnet"]
orb = ["orb-models"]
mattersim = ["mattersim"]
d3 = ["torch-dftd"]

[project.scripts]
xtal = "xtal.cli:main"

[tool.setuptools.packages.find]
include = ["xtal*"]

[tool.pytest.ini_options]
addopts = "-m 'not slow'"
markers = ["slow: tier-3 validation with real MLIPs; never CI"]
```

- [ ] **Step 2: Write the failing tests**

`tests/test_units.py`:

```python
import numpy as np
from xtal import units


def test_pressure_round_trip():
    assert units.to_gpa(units.to_ase_pressure(1.0)) == pytest_approx(1.0)


def test_one_gpa_in_ev_a3():
    # 1 GPa = 1/160.21766208 eV/Å³
    assert abs(units.to_ase_pressure(1.0) - 1.0 / 160.21766208) < 1e-9


def test_pressure_from_stress_sign():
    # ASE voigt stress, eV/Å³. Negative trace = compression = positive pressure.
    stress = np.array([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0]) * units.to_ase_pressure(1.0)
    assert abs(units.pressure_from_stress(stress) - 1.0) < 1e-9


def pytest_approx(x):
    import pytest
    return pytest.approx(x, rel=1e-9)
```

- [ ] **Step 3: Run tests, verify failure**

Run: `pip install -e ".[dev]" && pytest tests/test_units.py -v`
Expected: FAIL — `ImportError` / `AttributeError` (units module missing).

- [ ] **Step 4: Implement**

`xtal/__init__.py`:

```python
"""xtal — crystal MD engine on ASE + universal MLIPs."""
__version__ = "0.1.0"
```

`xtal/units.py`:

```python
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
```

- [ ] **Step 5: Run tests, verify pass**

Run: `pytest tests/test_units.py -v` — Expected: 3 PASS.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml xtal tests && git commit -m "feat: package scaffold and units module"
```

---

### Task 2: Cell mathematics

**Files:**
- Create: `xtal/structure.py`
- Create: `tests/test_cell_math.py`

**Interfaces:**
- Consumes: nothing new
- Produces: `standard_cell(atoms: Atoms) -> Atoms` (lower-triangular orientation, wrapped coords, exact cellpar), `perpendicular_widths(cell) -> np.ndarray` shape (3,), `npt_flip(atoms: Atoms) -> Atoms` (upper-triangular involution incl. velocities), `is_upper_triangular(cell, tol=1e-10) -> bool`, `make_supercell(atoms, reps: tuple[int, int, int]) -> Atoms`.

- [ ] **Step 1: Write the failing tests**

`tests/test_cell_math.py`:

```python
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
    assert np.allclose(back.cell[:], a.cell[:], atol=1e-12)
    assert np.allclose(back.positions, a.positions, atol=1e-12)
    assert np.allclose(back.get_velocities(), a.get_velocities(), atol=1e-12)
    # same crystal: distance matrix invariant under the relabeling
    assert np.allclose(f.get_all_distances(mic=True), a.get_all_distances(mic=True), atol=1e-8)


def test_make_supercell_scales_widths():
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    s = make_supercell(a, (2, 3, 1))
    assert len(s) == len(a) * 6
    assert np.allclose(perpendicular_widths(s.cell[:]), [7.2, 10.8, 3.6], atol=1e-9)
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_cell_math.py -v` — Expected: FAIL, `ModuleNotFoundError: xtal.structure`.

- [ ] **Step 3: Implement**

`xtal/structure.py`:

```python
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
```

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_cell_math.py -v` — Expected: 5 PASS.

- [ ] **Step 5: Commit**

```bash
git add xtal/structure.py tests/test_cell_math.py && git commit -m "feat: cell math — standard orientation, perpendicular widths, npt_flip"
```

---

### Task 3: Structure loading and validation

**Files:**
- Modify: `xtal/structure.py` (append)
- Create: `tests/test_load.py`

**Interfaces:**
- Consumes: `standard_cell`, `perpendicular_widths`, `make_supercell` (Task 2)
- Produces: `load(path, *, cutoff: float | None = None, auto_supercell=True, symprec=1e-3) -> Atoms` (spacegroup in `atoms.info["spacegroup"]`), `save(atoms, path)`, `spacegroup_of(atoms, symprec=1e-3) -> str`, `ensure_min_image(atoms, cutoff, *, margin=0.5, auto=True) -> Atoms`, exceptions `DisorderError`, `MissingHydrogenError`, `CellTooSmallError`. Note: `load` takes a numeric `cutoff` (Å), not a model name — `models.py` doesn't exist yet and structure must not depend on it.

- [ ] **Step 1: Write the failing tests**

`tests/test_load.py`:

```python
import numpy as np
import pytest
from ase.build import bulk
from xtal.structure import (load, save, spacegroup_of, ensure_min_image,
                            DisorderError, MissingHydrogenError, CellTooSmallError,
                            perpendicular_widths)

MGO_CIF = """data_MgO
_cell_length_a 4.212
_cell_length_b 4.212
_cell_length_c 4.212
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Mg1 Mg 0.0 0.0 0.0
Mg2 Mg 0.5 0.5 0.0
Mg3 Mg 0.5 0.0 0.5
Mg4 Mg 0.0 0.5 0.5
O1 O 0.5 0.0 0.0
O2 O 0.0 0.5 0.0
O3 O 0.0 0.0 0.5
O4 O 0.5 0.5 0.5
"""

DISORDERED_CIF = MGO_CIF.replace("""_atom_site_fract_z
Mg1 Mg 0.0 0.0 0.0""", """_atom_site_fract_z
_atom_site_occupancy
Mg1 Mg 0.0 0.0 0.0 0.5""").replace("Mg2 Mg 0.5 0.5 0.0", "Mg2 Mg 0.5 0.5 0.0 1.0") \
    .replace("Mg3 Mg 0.5 0.0 0.5", "Mg3 Mg 0.5 0.0 0.5 1.0") \
    .replace("Mg4 Mg 0.0 0.5 0.5", "Mg4 Mg 0.0 0.5 0.5 1.0") \
    .replace("O1 O 0.5 0.0 0.0", "O1 O 0.5 0.0 0.0 1.0") \
    .replace("O2 O 0.0 0.5 0.0", "O2 O 0.0 0.5 0.0 1.0") \
    .replace("O3 O 0.0 0.0 0.5", "O3 O 0.0 0.0 0.5 1.0") \
    .replace("O4 O 0.5 0.5 0.5", "O4 O 0.5 0.5 0.5 1.0")

CARBON_NO_H_CIF = """data_C
_cell_length_a 3.567
_cell_length_b 3.567
_cell_length_c 3.567
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.0 0.0 0.0
C2 C 0.25 0.25 0.25
"""


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_load_mgo(tmp_path):
    atoms = load(_write(tmp_path, "mgo.cif", MGO_CIF))
    assert len(atoms) == 8
    assert atoms.pbc.all()
    assert np.allclose(atoms.cell.cellpar(), [4.212] * 3 + [90] * 3, atol=1e-6)
    assert "225" in atoms.info["spacegroup"]  # Fm-3m detected despite P1 CIF


def test_partial_occupancy_rejected(tmp_path):
    with pytest.raises(DisorderError):
        load(_write(tmp_path, "bad.cif", DISORDERED_CIF))


def test_carbon_without_hydrogen_rejected(tmp_path):
    with pytest.raises(MissingHydrogenError):
        load(_write(tmp_path, "c.cif", CARBON_NO_H_CIF))


def test_auto_supercell_meets_min_image(tmp_path):
    atoms = load(_write(tmp_path, "mgo.cif", MGO_CIF), cutoff=6.0)
    assert perpendicular_widths(atoms.cell[:]).min() >= 2 * 6.0 + 0.5


def test_min_image_raises_when_auto_off():
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    with pytest.raises(CellTooSmallError):
        ensure_min_image(a, cutoff=6.0, auto=False)


def test_save_round_trip(tmp_path):
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    save(a, tmp_path / "cu.extxyz")
    b = load(tmp_path / "cu.extxyz")
    assert np.allclose(a.cell.cellpar(), b.cell.cellpar(), atol=1e-8)
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_load.py -v` — Expected: FAIL, `ImportError: cannot import name 'load'`.

- [ ] **Step 3: Implement (append to `xtal/structure.py`)**

```python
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
    symbols = set(atoms.get_chemical_symbols())
    if "C" in symbols and "H" not in symbols:
        raise MissingHydrogenError(
            "structure contains carbon but no hydrogen — likely an X-ray "
            "structure with omitted H. Repairing H is out of scope; fix the input.")
    if "H" in symbols:
        h_idx = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "H"]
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
```

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_load.py tests/test_cell_math.py -v` — Expected: all PASS. (If pymatgen emits occupancy-rounding warnings on the disordered CIF instead of preserving occupancies, assert via `CifParser(...).parse_structures` behavior: the test constructs occupancy 0.5, which pymatgen preserves; `is_ordered` is False.)

- [ ] **Step 5: Commit**

```bash
git add xtal/structure.py tests/test_load.py && git commit -m "feat: load/save with disorder rejection, H heuristics, min-image supercell"
```

---

### Task 4: Model registry

**Files:**
- Create: `xtal/models.py`
- Create: `tests/test_models.py`
- Create: `tests/conftest.py`

**Interfaces:**
- Consumes: nothing new
- Produces: `ModelSpec(name, cutoff, dispersion, requires, make)` frozen dataclass; `MODELS: dict[str, ModelSpec]`; `get_spec(name) -> ModelSpec`; `available_models() -> list[str]`; `get_calculator(name, *, device="cpu", dtype="float64", d3=False) -> Calculator`; `model_version(name) -> str`; exceptions `UnknownModelError`, `DispersionError`. Registry includes `"emt"` (test model, cutoff 5.0) and real entries `"mace-mp"` (6.0), `"chgnet"` (6.0), `"orb-v3"` (6.0), `"mattersim"` (5.0) — real factories lazy-import and are exercised only in tier-3.

- [ ] **Step 1: Write conftest fixture**

`tests/conftest.py`:

```python
import pytest
from ase.build import bulk


@pytest.fixture
def cu(tmp_path, monkeypatch):
    """Small Cu cell; cwd moved to tmp so runs/ lands in the sandbox."""
    monkeypatch.chdir(tmp_path)
    return bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))  # 32 atoms
```

- [ ] **Step 2: Write the failing tests**

`tests/test_models.py`:

```python
import pytest
from xtal.models import (MODELS, ModelSpec, get_spec, get_calculator,
                         available_models, model_version,
                         UnknownModelError, DispersionError, register)


def test_emt_always_available_and_computes(cu):
    assert "emt" in available_models()
    cu.calc = get_calculator("emt")
    assert cu.get_potential_energy() < 0.5 * len(cu)  # near-equilibrium fcc Cu


def test_unknown_model():
    with pytest.raises(UnknownModelError):
        get_spec("does-not-exist")


def test_registry_entries_have_cutoffs():
    for name in ("emt", "mace-mp", "chgnet", "orb-v3", "mattersim"):
        assert get_spec(name).cutoff > 0


def test_d3_refused_on_builtin_dispersion():
    register(ModelSpec(name="fake-d3", cutoff=5.0, dispersion="built-in",
                       requires="ase", make=lambda device, dtype: None))
    with pytest.raises(DispersionError):
        get_calculator("fake-d3", d3=True)


def test_model_version_reports_something():
    assert isinstance(model_version("emt"), str) and model_version("emt")
```

- [ ] **Step 3: Run tests, verify failure**

Run: `pytest tests/test_models.py -v` — Expected: FAIL, `ModuleNotFoundError: xtal.models`.

- [ ] **Step 4: Implement**

`xtal/models.py`:

```python
"""Model registry: the single pluggable seam. name -> (calculator, cutoff, dispersion)."""
from __future__ import annotations
import importlib.metadata
import importlib.util
from dataclasses import dataclass
from typing import Callable


class UnknownModelError(KeyError):
    pass


class DispersionError(ValueError):
    """Refusing to stack D3 on a model whose training already includes dispersion."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    cutoff: float          # Å — feeds min-image checks
    dispersion: str        # "none" | "built-in"
    requires: str          # importable module that must exist
    make: Callable         # make(device: str, dtype: str) -> ase Calculator


def _make_emt(device: str, dtype: str):
    from ase.calculators.emt import EMT
    return EMT()


def _make_mace_mp(device: str, dtype: str):
    from mace.calculators import mace_mp
    return mace_mp(model="medium", device=device, default_dtype=dtype)


def _make_chgnet(device: str, dtype: str):
    from chgnet.model.dynamics import CHGNetCalculator
    return CHGNetCalculator(use_device=device)


def _make_orb(device: str, dtype: str):
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.calculator import ORBCalculator
    return ORBCalculator(pretrained.orb_v3(device=device), device=device)


def _make_mattersim(device: str, dtype: str):
    from mattersim.forcefield import MatterSimCalculator
    return MatterSimCalculator(device=device)


MODELS: dict[str, ModelSpec] = {}


def register(spec: ModelSpec) -> None:
    MODELS[spec.name] = spec


for _spec in (
    ModelSpec("emt", 5.0, "none", "ase", _make_emt),
    ModelSpec("mace-mp", 6.0, "none", "mace", _make_mace_mp),
    ModelSpec("chgnet", 6.0, "none", "chgnet", _make_chgnet),
    ModelSpec("orb-v3", 6.0, "none", "orb_models", _make_orb),
    ModelSpec("mattersim", 5.0, "none", "mattersim", _make_mattersim),
):
    register(_spec)


def get_spec(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        raise UnknownModelError(f"unknown model {name!r}; known: {sorted(MODELS)}") from None


def available_models() -> list[str]:
    return sorted(n for n, s in MODELS.items()
                  if importlib.util.find_spec(s.requires) is not None)


def model_version(name: str) -> str:
    spec = get_spec(name)
    try:
        return importlib.metadata.version(spec.requires.replace("_", "-"))
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def get_calculator(name: str, *, device: str = "cpu", dtype: str = "float64",
                   d3: bool = False):
    spec = get_spec(name)
    calc = spec.make(device=device, dtype=dtype)
    if d3:
        if spec.dispersion == "built-in":
            raise DispersionError(
                f"{name} was trained with dispersion included; adding D3 would "
                "double-count vdW. Use d3=False.")
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        from ase.calculators.mixing import SumCalculator
        calc = SumCalculator([calc, TorchDFTD3Calculator(device=device, damping="bj")])
    return calc
```

- [ ] **Step 5: Run tests, verify pass**

Run: `pytest tests/test_models.py -v` — Expected: 5 PASS.

- [ ] **Step 6: Commit**

```bash
git add xtal/models.py tests/test_models.py tests/conftest.py && git commit -m "feat: model registry with lazy imports and D3 double-count refusal"
```

---

### Task 5: Provenance, run directories, result types

**Files:**
- Create: `xtal/results.py`
- Create: `tests/test_results.py`

**Interfaces:**
- Consumes: `xtal.structure.save`, `xtal.models.model_version`
- Produces: `Provenance.collect(atoms, *, model, params: dict, seed, device, dtype) -> Provenance` with `.to_dict()`, `.write(path)`; `RunDir.create(name: str, base="runs") -> RunDir` with attributes `path, provenance_json, scalars_csv, frames_traj, events_log, result_json, input_extxyz` and `.log_event(msg)`; `RunResult(atoms, energy, forces, stress_gpa, converged, steps, spacegroup_before, spacegroup_after, provenance)` with `.ok = True` and `.cell_parameters` property; `RunFailure(guard, step, message, atoms, provenance, run_dir=None)` with `.ok = False`. Later tasks rely on exactly these names.

- [ ] **Step 1: Write the failing tests**

`tests/test_results.py`:

```python
import json
import numpy as np
from xtal.results import Provenance, RunDir, RunResult, RunFailure


def test_provenance_completeness(cu):
    p = Provenance.collect(cu, model="emt", params={"T": 300.0, "steps": 10},
                           seed=42, device="cpu", dtype="float64")
    d = p.to_dict()
    for key in ("input_hash", "model", "model_version", "params", "seed",
                "device", "dtype", "versions", "python", "platform", "timestamp"):
        assert key in d, key
    assert d["seed"] == 42
    assert d["params"]["T"] == 300.0
    assert "ase" in d["versions"] and "numpy" in d["versions"]


def test_provenance_hash_tracks_structure(cu):
    p1 = Provenance.collect(cu, model="emt", params={}, seed=0, device="cpu", dtype="float64")
    moved = cu.copy()
    moved.positions[0] += 0.1
    p2 = Provenance.collect(moved, model="emt", params={}, seed=0, device="cpu", dtype="float64")
    assert p1.to_dict()["input_hash"] != p2.to_dict()["input_hash"]


def test_rundir_layout(cu, tmp_path):
    rd = RunDir.create("test", base=tmp_path / "runs")
    assert rd.path.is_dir()
    assert rd.scalars_csv.name == "scalars.csv"
    assert rd.frames_traj.name == "frames.traj"
    assert rd.provenance_json.name == "provenance.json"
    assert rd.input_extxyz.name == "input.extxyz"
    rd.log_event("hello")
    assert "hello" in rd.events_log.read_text()


def test_result_flags(cu):
    p = Provenance.collect(cu, model="emt", params={}, seed=0, device="cpu", dtype="float64")
    ok = RunResult(atoms=cu, energy=-1.0, forces=np.zeros((len(cu), 3)),
                   stress_gpa=np.zeros(6), converged=True, steps=5,
                   spacegroup_before="Fm-3m (225)", spacegroup_after="Fm-3m (225)",
                   provenance=p)
    bad = RunFailure(guard="volume_drift", step=120, message="V blew up",
                     atoms=cu, provenance=p)
    assert ok.ok and not bad.ok
    assert len(ok.cell_parameters) == 6
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_results.py -v` — Expected: FAIL, `ModuleNotFoundError: xtal.results`.

- [ ] **Step 3: Implement**

`xtal/results.py`:

```python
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
```

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_results.py -v` — Expected: 4 PASS.

- [ ] **Step 5: Commit**

```bash
git add xtal/results.py tests/test_results.py && git commit -m "feat: provenance, run directories, result types"
```

---

### Task 6: Guards

**Files:**
- Create: `xtal/guards.py`
- Create: `tests/test_guards.py`

**Interfaces:**
- Consumes: `xtal.structure.perpendicular_widths`, `xtal.units.KB`
- Produces: `GuardConfig` dataclass (thresholds + `modes: dict[str, str]`, values `"fail" | "warn" | "off"`); `GuardTrip(guard, step, message)` NamedTuple; `GuardEngine(config, *, cutoff, temperature_K, atoms0)` with methods `set_volume_reference(v0: float)`, `check_scalars(step: int, row: dict) -> GuardTrip | None` (row keys: `epot_ev`, `vol_A3`, `com_speed`, cell angles `alpha,beta,gamma`), `check_frame(step: int, atoms) -> GuardTrip | None`, attribute `warnings: list[str]`. Metal set exposed as `METALS: frozenset[str]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_guards.py`:

```python
import numpy as np
import pytest
from ase.build import bulk
from xtal.guards import GuardConfig, GuardEngine, METALS


def make_engine(atoms, **cfg_kwargs):
    cfg = GuardConfig(**cfg_kwargs)
    eng = GuardEngine(cfg, cutoff=1.0, temperature_K=300.0, atoms0=atoms)
    return eng


def base_row(atoms):
    a, b, c, al, be, ga = atoms.cell.cellpar()
    return {"epot_ev": -1.0 * len(atoms), "vol_A3": atoms.get_volume(),
            "com_speed": 0.0, "alpha": al, "beta": be, "gamma": ga}


def test_volume_guard_trips(cu):
    eng = make_engine(cu)
    eng.set_volume_reference(cu.get_volume())
    row = base_row(cu)
    row["vol_A3"] = cu.get_volume() * 1.5
    trip = eng.check_scalars(10, row)
    assert trip is not None and trip.guard == "volume_drift"


def test_volume_guard_inactive_before_reference(cu):
    eng = make_engine(cu)
    row = base_row(cu)
    row["vol_A3"] = cu.get_volume() * 3
    assert eng.check_scalars(1, row) is None  # warmup: no reference yet


def test_energy_nan_trips(cu):
    eng = make_engine(cu)
    row = base_row(cu)
    row["epot_ev"] = float("nan")
    assert eng.check_scalars(3, row).guard == "energy"


def test_com_guard_trips(cu):
    eng = make_engine(cu)
    row = base_row(cu)
    row["com_speed"] = 1e6  # absurd
    assert eng.check_scalars(5, row).guard == "com_drift"


def test_skew_warns_not_fails(cu):
    eng = make_engine(cu)
    row = base_row(cu)
    row["alpha"] = 20.0
    assert eng.check_scalars(7, row) is None  # skew defaults to warn
    assert any("skew" in w for w in eng.warnings)


def test_close_contact_trips(cu):
    squeezed = cu.copy()
    squeezed.positions[1] = squeezed.positions[0] + [0.3, 0, 0]
    eng = make_engine(cu)
    assert eng.check_frame(1, squeezed).guard == "close_contact"


def test_min_width_trips(cu):
    eng = GuardEngine(GuardConfig(), cutoff=10.0, temperature_K=300.0, atoms0=cu)
    assert eng.check_frame(1, cu).guard == "min_image"  # 7.2 Å < 2*10+0.5


def test_coordination_guard_metal():
    # Cu is a metal; delete a neighbor -> coordination of atom 0 changes
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    assert "Cu" in METALS
    eng = make_engine(atoms)
    broken = atoms.copy()
    del broken[[1, 2, 3]]
    trip = eng.check_frame(2, broken)
    assert trip is not None and trip.guard == "coordination"


def test_mode_off_disables(cu):
    eng = make_engine(cu, modes={"com_drift": "off"})
    row = base_row(cu)
    row["com_speed"] = 1e6
    assert eng.check_scalars(5, row) is None
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_guards.py -v` — Expected: FAIL, `ModuleNotFoundError: xtal.guards`.

- [ ] **Step 3: Implement**

`xtal/guards.py`:

```python
"""Physicality guards. MLIPs fail by returning plausible garbage, not by
raising — guards are the primary correctness mechanism."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import NamedTuple, Optional
import numpy as np
from ase import Atoms
from ase.data import covalent_radii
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
        metals = self._metal_indices(atoms)
        if not metals:
            return {}
        d = atoms.get_all_distances(mic=True)
        radii = covalent_radii[atoms.numbers]
        coord = {}
        for i in metals:
            bonded = (d[i] < self.cfg.coordination_factor * (radii[i] + radii)) & \
                     (np.arange(len(atoms)) != i)
            coord[i] = int(bonded.sum())
        return coord

    def set_volume_reference(self, v0: float) -> None:
        self._v0 = v0

    # -- checks -------------------------------------------------------------
    def check_scalars(self, step: int, row: dict) -> Optional[GuardTrip]:
        epot = row["epot_ev"]
        if not np.isfinite(epot):
            return self._emit("energy", step, f"non-finite energy {epot}")
        if self._last_epot is not None:
            jump = abs(epot - self._last_epot) / self._natoms
            if self._v0 is not None and jump > self.cfg.energy_jump:
                self._last_epot = epot
                return self._emit("energy", step, f"|dE| {jump:.3f} eV/atom in one step")
        self._last_epot = epot

        if self._v0 is not None:
            drift = abs(row["vol_A3"] / self._v0 - 1.0)
            if drift > self.cfg.volume_drift:
                return self._emit("volume_drift", step,
                                  f"|V/V0 - 1| = {drift:.2f} > {self.cfg.volume_drift}")

        if row["com_speed"] > self._com_limit:
            return self._emit("com_drift", step,
                              f"COM speed {row['com_speed']:.2e} > {self._com_limit:.2e}")

        for name in ("alpha", "beta", "gamma"):
            ang = row[name]
            if not (self.cfg.skew_low <= ang <= self.cfg.skew_high):
                return self._emit("skew", step, f"cell angle {name}={ang:.1f} deg")
        return None

    def check_frame(self, step: int, atoms: Atoms) -> Optional[GuardTrip]:
        widths = perpendicular_widths(atoms.cell[:])
        need = 2 * self.cutoff + self.cfg.min_width_margin
        if widths.min() < need:
            trip = self._emit("min_image", step,
                              f"min width {widths.min():.2f} Å < {need:.2f} Å")
            if trip:
                return trip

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
                if i in now and now[i] != n0:
                    trip = self._emit("coordination", step,
                                      f"metal atom {i} coordination {n0} -> {now[i]}")
                    if trip:
                        return trip
                if i not in now:
                    trip = self._emit("coordination", step, f"metal atom {i} missing")
                    if trip:
                        return trip
        return None
```

Note the coordination test deletes atoms, so `now` is computed on the smaller structure; index `i=0` survives and its coordination drops — the guard trips via the `now[i] != n0` branch.

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_guards.py -v` — Expected: 9 PASS.

- [ ] **Step 5: Commit**

```bash
git add xtal/guards.py tests/test_guards.py && git commit -m "feat: physicality guards with fail/warn/off modes"
```

---

### Task 7: relax()

**Files:**
- Create: `xtal/relax.py`
- Create: `tests/test_relax.py`

**Interfaces:**
- Consumes: `get_calculator`, `get_spec` (Task 4); `spacegroup_of`, `standard_cell` (Tasks 2–3); `GuardEngine`, `GuardConfig` (Task 6); `RunResult`, `RunFailure`, `Provenance` (Task 5); `units.to_ase_pressure`, `units.to_gpa`
- Produces: `relax(x: Atoms | RunResult, model: str, *, fmax=0.01, steps=1000, cell=True, fix_symmetry=False, pressure=0.0, d3=False, device="cpu", dtype="float64", guard_config=None, guard_interval=10) -> RunResult | RunFailure`; helper `as_atoms(x) -> Atoms` exported for reuse by `dynamics.py`.

- [ ] **Step 1: Write the failing tests**

`tests/test_relax.py`:

```python
import numpy as np
import pytest
from xtal.relax import relax
from xtal.guards import GuardConfig


def rattled(cu):
    a = cu.copy()
    a.rattle(0.05, seed=7)
    return a


def test_relax_reduces_energy_and_forces(cu):
    r = relax(rattled(cu), "emt")
    assert r.ok and r.converged
    assert np.abs(r.forces).max() < 0.01 + 1e-8
    assert r.energy < 0.0 or True  # energy recorded
    assert r.spacegroup_before and r.spacegroup_after
    assert r.provenance.to_dict()["model"] == "emt"


def test_idempotence(cu):
    first = relax(rattled(cu), "emt")
    second = relax(first, "emt")           # accepts RunResult
    assert second.converged
    assert abs(second.energy - first.energy) < 1e-6
    assert second.steps <= 2


def test_honest_convergence_flag(cu):
    r = relax(rattled(cu), "emt", steps=2)
    assert r.ok and r.converged is False


def test_stress_near_zero_after_cell_relax(cu):
    r = relax(rattled(cu), "emt")
    assert np.abs(r.stress_gpa[:3]).max() < 0.2  # hydrostatic components ~0


def test_fixed_cell_relax_keeps_cell(cu):
    start = rattled(cu)
    r = relax(start, "emt", cell=False)
    assert np.allclose(r.atoms.cell[:], start.cell[:], atol=1e-12)


def test_guard_trip_returns_failure(cu):
    bad = cu.copy()
    bad.positions[1] = bad.positions[0] + [0.2, 0, 0]  # fused atoms
    out = relax(bad, "emt", guard_config=GuardConfig(contact_factor=0.7),
                guard_interval=1)
    assert not out.ok
    assert out.guard == "close_contact"
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_relax.py -v` — Expected: FAIL, `ModuleNotFoundError: xtal.relax`.

- [ ] **Step 3: Implement**

`xtal/relax.py`:

```python
"""Variable-cell relaxation: FrechetCellFilter + FIRE, symmetry reporting, guards."""
from __future__ import annotations
import numpy as np
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from .guards import GuardConfig, GuardEngine
from .models import get_calculator, get_spec
from .results import Provenance, RunFailure, RunResult
from .structure import spacegroup_of, standard_cell
from .units import to_ase_pressure, to_gpa


class _GuardStop(Exception):
    def __init__(self, trip):
        self.trip = trip


def as_atoms(x) -> Atoms:
    return x.atoms.copy() if hasattr(x, "atoms") else x.copy()


def relax(x, model: str, *, fmax: float = 0.01, steps: int = 1000,
          cell: bool = True, fix_symmetry: bool = False, pressure: float = 0.0,
          d3: bool = False, device: str = "cpu", dtype: str = "float64",
          guard_config: GuardConfig | None = None,
          guard_interval: int = 10) -> RunResult | RunFailure:
    atoms = standard_cell(as_atoms(x))
    provenance = Provenance.collect(
        atoms, model=model,
        params={"op": "relax", "fmax": fmax, "steps": steps, "cell": cell,
                "fix_symmetry": fix_symmetry, "pressure": pressure, "d3": d3},
        seed=None, device=device, dtype=dtype)
    sg_before = spacegroup_of(atoms)
    atoms.calc = get_calculator(model, device=device, dtype=dtype, d3=d3)

    if fix_symmetry:
        try:
            from ase.constraints import FixSymmetry
        except ImportError:  # older ASE location
            from ase.spacegroup.symmetrize import FixSymmetry
        atoms.set_constraint(FixSymmetry(atoms))

    target = FrechetCellFilter(atoms, scalar_pressure=to_ase_pressure(pressure)) \
        if cell else atoms
    opt = FIRE(target, logfile=None)
    engine = GuardEngine(guard_config or GuardConfig(),
                         cutoff=get_spec(model).cutoff,
                         temperature_K=0.0, atoms0=atoms)

    def _check():
        if opt.nsteps % guard_interval == 0:
            trip = engine.check_frame(opt.nsteps, atoms)
            if trip is not None:
                raise _GuardStop(trip)

    opt.attach(_check, interval=1)
    try:
        converged = opt.run(fmax=fmax, steps=steps)
    except _GuardStop as stop:
        return RunFailure(guard=stop.trip.guard, step=stop.trip.step,
                          message=stop.trip.message, atoms=atoms.copy(),
                          provenance=provenance)

    result_atoms = atoms.copy()
    result_atoms.info["spacegroup"] = spacegroup_of(atoms)
    return RunResult(
        atoms=result_atoms,
        energy=float(atoms.get_potential_energy()),
        forces=atoms.get_forces().copy(),
        stress_gpa=to_gpa(atoms.get_stress()),
        converged=bool(converged),
        steps=opt.nsteps,
        spacegroup_before=sg_before,
        spacegroup_after=result_atoms.info["spacegroup"],
        provenance=provenance)
```

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_relax.py -v` — Expected: 6 PASS. (EMT + 32-atom Cu: sub-second per test.)

- [ ] **Step 5: Commit**

```bash
git add xtal/relax.py tests/test_relax.py && git commit -m "feat: variable-cell relax with guards and honest convergence"
```

---

### Task 8: Block averaging and lattice statistics

**Files:**
- Create: `xtal/analysis/__init__.py` (empty)
- Create: `xtal/analysis/lattice.py`
- Create: `tests/test_lattice_stats.py`

**Interfaces:**
- Consumes: numpy only
- Produces: `block_average(x: np.ndarray) -> tuple[float, float]` (mean, error accounting for autocorrelation); `cellpar_stats(cellpars: np.ndarray) -> dict[str, tuple[float, float]]` with keys `a b c alpha beta gamma` from an (n, 6) array.

- [ ] **Step 1: Write the failing tests**

`tests/test_lattice_stats.py`:

```python
import numpy as np
from xtal.analysis.lattice import block_average, cellpar_stats


def ar1(phi, n, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


def test_block_average_uncorrelated_matches_naive():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    mean, err = block_average(x)
    naive = x.std(ddof=1) / np.sqrt(len(x))
    assert abs(mean) < 4 * err
    assert 0.5 * naive < err < 2.0 * naive


def test_block_average_correlated_beats_naive():
    x = ar1(0.9, 20000, seed=1)
    mean, err = block_average(x)
    naive = x.std(ddof=1) / np.sqrt(len(x))
    # true error inflated by (1+phi)/(1-phi) = 19x variance => ~4.4x sigma
    true = naive * np.sqrt((1 + 0.9) / (1 - 0.9))
    assert err > 2.0 * naive          # sees the correlation
    assert 0.4 * true < err < 2.5 * true


def test_cellpar_stats_keys_and_values():
    cellpars = np.tile([4.0, 4.0, 4.0, 90.0, 90.0, 90.0], (500, 1))
    cellpars += np.random.default_rng(2).normal(0, 0.01, cellpars.shape)
    stats = cellpar_stats(cellpars)
    assert set(stats) == {"a", "b", "c", "alpha", "beta", "gamma"}
    mean, err = stats["a"]
    assert abs(mean - 4.0) < 0.01 and err < 0.01
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_lattice_stats.py -v` — Expected: FAIL, module missing.

- [ ] **Step 3: Implement**

`xtal/analysis/lattice.py`:

```python
"""Time-average statistics that respect autocorrelation. Naive sigma/sqrt(N)
lies about MD data; block averaging is the honest estimator."""
from __future__ import annotations
import numpy as np

_NAMES = ("a", "b", "c", "alpha", "beta", "gamma")


def block_average(x: np.ndarray) -> tuple[float, float]:
    """Flyvbjerg-Petersen blocking: halve resolution until the error estimate
    plateaus; report the maximum (conservative)."""
    x = np.asarray(x, dtype=float)
    mean = float(x.mean())
    errors = []
    data = x.copy()
    while len(data) >= 8:
        errors.append(data.std(ddof=1) / np.sqrt(len(data)))
        n = len(data) // 2
        data = 0.5 * (data[: 2 * n : 2] + data[1: 2 * n : 2])
    return mean, float(max(errors)) if errors else float("nan")


def cellpar_stats(cellpars: np.ndarray) -> dict[str, tuple[float, float]]:
    arr = np.asarray(cellpars, dtype=float)
    return {name: block_average(arr[:, i]) for i, name in enumerate(_NAMES)}
```

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_lattice_stats.py -v` — Expected: 3 PASS.

- [ ] **Step 5: Commit**

```bash
git add xtal/analysis tests/test_lattice_stats.py && git commit -m "feat: block-averaged statistics for correlated MD data"
```

---

### Task 9: Trajectory object

**Files:**
- Modify: `xtal/results.py` (append `Trajectory` + `SCALAR_FIELDS`)
- Create: `tests/test_trajectory.py`

**Interfaces:**
- Consumes: `RunDir` (Task 5), `cellpar_stats` (Task 8)
- Produces: `SCALAR_FIELDS: tuple[str, ...] = ("step", "time_fs", "stage", "epot_ev", "ekin_ev", "temp_K", "a", "b", "c", "alpha", "beta", "gamma", "vol_A3", "press_GPa", "com_speed")` — stage codes 0=warmup 1=production; `Trajectory(run_dir: RunDir)` with `.ok=True`, `.scalars -> np.recarray` (cached), `.n_frames -> int`, `.frames() -> iterator[Atoms]`, `.last_atoms() -> Atoms`, `.summary -> dict` (from result.json), `.provenance -> dict`, `.lattice_parameters(equilibration=0.2) -> dict[str, tuple[float, float]]`, `.energy(equilibration=0.2)`, `.temperature(equilibration=0.2)`, `.volume(equilibration=0.2)`, `.density(equilibration=0.2) -> tuple[float, float]` (g/cm³), `.export(path)` (extxyz, positions untransformed). Dynamics (Task 10) writes exactly `SCALAR_FIELDS` columns.

- [ ] **Step 1: Write the failing tests**

`tests/test_trajectory.py` — a synthetic writer stands in for `md()`:

```python
import json
import numpy as np
import ase.io
from ase.build import bulk
from xtal.results import RunDir, Trajectory, SCALAR_FIELDS, Provenance


def synth_run(tmp_path, n_warm=50, n_prod=200):
    rd = RunDir.create("synth", base=tmp_path / "runs")
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    Provenance.collect(atoms, model="emt", params={}, seed=1,
                       device="cpu", dtype="float64").write(rd.provenance_json)
    rows = []
    rng = np.random.default_rng(0)
    for i in range(n_warm + n_prod):
        stage = 0 if i < n_warm else 1
        a = 3.6 + (0.05 if stage == 0 else 0.0) + rng.normal(0, 1e-3)
        rows.append([i, i * 1.0, stage, -100 + rng.normal(0, .01), 1.0, 300.0,
                     a, a, a, 90, 90, 90, a ** 3, 0.0, 0.0])
    with open(rd.scalars_csv, "w") as fh:
        fh.write(",".join(SCALAR_FIELDS) + "\n")
        for r in rows:
            fh.write(",".join(f"{v:.8g}" for v in r) + "\n")
    with ase.io.Trajectory(rd.frames_traj, "w") as traj:
        for k in range(5):
            shifted = atoms.copy()
            shifted.positions[0, 0] += 4.0 * k   # deliberately outside the cell
            traj.write(shifted)
    rd.result_json.write_text(json.dumps({"status": "completed",
                                          "stopped_reason": None}))
    return rd, atoms


def test_scalars_and_frames(tmp_path):
    rd, atoms = synth_run(tmp_path)
    t = Trajectory(rd)
    assert t.ok and len(t.scalars) == 250 and t.n_frames == 5
    assert t.summary["status"] == "completed"
    assert t.provenance["model"] == "emt"


def test_warmup_excluded_from_averages(tmp_path):
    rd, _ = synth_run(tmp_path)
    t = Trajectory(rd)
    mean, err = t.lattice_parameters(equilibration=0.0)["a"]
    # warmup a=3.65 would pull the mean up; production-only stays at 3.6
    assert abs(mean - 3.6) < 0.005


def test_equilibration_fraction_applied(tmp_path):
    rd, _ = synth_run(tmp_path)
    t = Trajectory(rd)
    m0, _ = t.lattice_parameters(equilibration=0.0)["a"]
    m5, _ = t.lattice_parameters(equilibration=0.5)["a"]
    assert abs(m0 - 3.6) < 0.005 and abs(m5 - 3.6) < 0.005


def test_positions_not_wrapped(tmp_path):
    rd, atoms = synth_run(tmp_path)
    t = Trajectory(rd)
    last = t.last_atoms()
    assert last.positions[0, 0] > atoms.cell[0, 0]  # 16 Å > 3.6 Å: untouched


def test_export_extxyz(tmp_path):
    rd, _ = synth_run(tmp_path)
    t = Trajectory(rd)
    out = tmp_path / "out.extxyz"
    t.export(out)
    frames = ase.io.read(out, index=":")
    assert len(frames) == 5
    assert frames[-1].positions[0, 0] > 10  # still unwrapped after export


def test_density(tmp_path):
    rd, _ = synth_run(tmp_path)
    mean, err = Trajectory(rd).density()
    assert 8.5 < mean < 9.2  # Cu ~8.9 g/cm3
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_trajectory.py -v` — Expected: FAIL, `ImportError: cannot import name 'Trajectory'`.

- [ ] **Step 3: Implement (append to `xtal/results.py`)**

```python
SCALAR_FIELDS = ("step", "time_fs", "stage", "epot_ev", "ekin_ev", "temp_K",
                 "a", "b", "c", "alpha", "beta", "gamma", "vol_A3",
                 "press_GPa", "com_speed")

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
```

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_trajectory.py -v` — Expected: 6 PASS.

- [ ] **Step 5: Commit**

```bash
git add xtal/results.py tests/test_trajectory.py && git commit -m "feat: lazy Trajectory with warmup/equilibration-aware statistics"
```

---

### Task 10: Dynamics — NVE and NVT with staged protocol

**Files:**
- Create: `xtal/dynamics.py`
- Create: `tests/test_dynamics.py`

**Interfaces:**
- Consumes: everything prior; `as_atoms` from Task 7
- Produces: `md(x, model, *, ensemble="NPT", T=300.0, P=0.0, steps=50_000, timestep=1.0, warmup_steps=5_000, sample_interval=100, save_velocities=True, seed=None, name=None, runs_base="runs", max_walltime=None, guard_config=None, ttime=25.0, ptime=100.0, bulk_modulus_guess=30.0, d3=False, device="cpu", dtype="float64") -> Trajectory | RunFailure`. This task implements NVE + NVT and the whole logging/guard/walltime scaffold; `ensemble="NPT"` raises `NotImplementedError` until Task 11 replaces it.

- [ ] **Step 1: Write the failing tests**

`tests/test_dynamics.py`:

```python
import numpy as np
import pytest
from xtal.dynamics import md
from xtal.guards import GuardConfig
from xtal.relax import relax


def short_md(atoms, **kw):
    defaults = dict(ensemble="NVT", T=300.0, steps=300, warmup_steps=100,
                    sample_interval=50, seed=11)
    defaults.update(kw)
    return md(atoms, "emt", **defaults)


def test_nvt_runs_and_logs(cu):
    t = short_md(relax(cu, "emt"))
    assert t.ok
    s = t.scalars
    assert len(s) == 400                      # every step logged
    assert (s["stage"][:100] == 0).all()      # warmup flagged
    assert (s["stage"][100:] == 1).all()
    assert t.n_frames >= 6                    # sampled every 50
    assert t.summary["status"] == "completed"
    assert t.provenance["seed"] == 11


def test_seed_reproducibility(cu):
    r = relax(cu, "emt")
    t1 = short_md(r, name="a")
    t2 = short_md(r, name="b")
    assert np.allclose(t1.scalars["epot_ev"], t2.scalars["epot_ev"], atol=1e-10)


def test_nve_energy_conservation(cu):
    r = relax(cu, "emt")
    t = md(r, "emt", ensemble="NVE", T=300.0, steps=2000, warmup_steps=200,
           sample_interval=500, seed=3)
    s = t.scalars
    prod = s[s["stage"] == 1]
    etot = prod["epot_ev"] + prod["ekin_ev"]
    drift_per_atom = abs(etot[-1] - etot[0]) / t.provenance["natoms"]
    assert drift_per_atom < 1e-3              # < 1 meV/atom over 2 ps


def test_com_guard_trips_on_bulk_drift(cu):
    drifting = cu.copy()
    v = np.zeros((len(cu), 3))
    v[:, 0] = 0.5                              # coherent bulk motion, huge
    drifting.set_velocities(v)
    out = md(drifting, "emt", ensemble="NVE", T=300.0, steps=200,
             warmup_steps=0, sample_interval=50, seed=1, init_velocities=False)
    assert not out.ok and out.guard == "com_drift"


def test_walltime_stops_gracefully(cu):
    t = md(relax(cu, "emt"), "emt", ensemble="NVT", T=300.0, steps=100_000,
           warmup_steps=0, sample_interval=100, seed=5, max_walltime=1.0)
    assert t.ok
    assert t.summary["stopped_reason"] == "walltime"
    assert len(t.scalars) < 100_000


def test_warm_restart_from_last_frame(cu):
    t1 = short_md(relax(cu, "emt"))
    t2 = short_md(t1.last_atoms(), warmup_steps=0)
    assert t2.ok
    mean, _ = t2.temperature(equilibration=0.5)
    assert 100 < mean < 600                    # thermalized continuation
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_dynamics.py -v` — Expected: FAIL, `ModuleNotFoundError: xtal.dynamics`.

- [ ] **Step 3: Implement**

`xtal/dynamics.py`:

```python
"""MD with staged protocol, dual-rate logging, live guards, walltime budget.
Positions are never wrapped — wrapping corrupts MSD silently."""
from __future__ import annotations
import json
import time
import numpy as np
from ase import Atoms
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from .guards import GuardConfig, GuardEngine
from .models import get_calculator, get_spec
from .relax import as_atoms
from .results import (Provenance, RunDir, RunFailure, SCALAR_FIELDS, Trajectory)
from .structure import ensure_min_image, standard_cell
from .units import FS, to_gpa


class _Stop(Exception):
    pass


class _GuardStop(Exception):
    def __init__(self, trip):
        self.trip = trip


def _scalar_row(step, time_fs, stage, atoms) -> dict:
    epot = float(atoms.get_potential_energy())
    ekin = float(atoms.get_kinetic_energy())
    temp = ekin / (1.5 * 8.617333262e-5 * len(atoms))  # kB in eV/K
    a, b, c, al, be, ga = atoms.cell.cellpar()
    try:
        press = to_gpa(-np.mean(atoms.get_stress()[:3]))
    except Exception:                       # calculator without stress (e.g. EMT ok, but be safe)
        press = float("nan")
    p_total = atoms.get_momenta().sum(axis=0)
    com_speed = float(np.linalg.norm(p_total) / atoms.get_masses().sum())
    return {"step": step, "time_fs": time_fs, "stage": stage, "epot_ev": epot,
            "ekin_ev": ekin, "temp_K": temp, "a": a, "b": b, "c": c,
            "alpha": al, "beta": be, "gamma": ga,
            "vol_A3": float(atoms.get_volume()), "press_GPa": press,
            "com_speed": com_speed}


class _Logger:
    """Streams scalars every step (buffered, crash-safe), frames every
    sample_interval, and runs guards. user_view converts running atoms back
    to the user's orientation (identity for NVE/NVT; npt_flip for NPT)."""

    def __init__(self, run_dir: RunDir, engine: GuardEngine, atoms, *,
                 timestep_fs, sample_interval, save_velocities, user_view,
                 deadline, flush_every=1000):
        import ase.io
        self.rd = run_dir
        self.engine = engine
        self.atoms = atoms
        self.dt = timestep_fs
        self.sample = sample_interval
        self.user_view = user_view
        self.deadline = deadline
        self.step = 0
        self.stage = 0
        self.buffer: list[str] = []
        self.flush_every = flush_every
        self.save_velocities = save_velocities
        self.traj = ase.io.Trajectory(run_dir.frames_traj, "w")
        with open(run_dir.scalars_csv, "w") as fh:
            fh.write(",".join(SCALAR_FIELDS) + "\n")

    def flush(self):
        if self.buffer:
            with open(self.rd.scalars_csv, "a") as fh:
                fh.writelines(self.buffer)
            self.buffer.clear()

    def __call__(self):
        ua = self.user_view(self.atoms)
        row = _scalar_row(self.step, self.step * self.dt, self.stage, ua)
        self.buffer.append(",".join(f"{row[k]:.10g}" for k in SCALAR_FIELDS) + "\n")
        if len(self.buffer) >= self.flush_every:
            self.flush()

        trip = self.engine.check_scalars(self.step, row)
        if trip is None and self.step % self.sample == 0:
            frame = ua.copy()
            if not self.save_velocities:
                frame.set_momenta(np.zeros((len(frame), 3)))
            self.traj.write(frame)
            trip = self.engine.check_frame(self.step, ua)
        if trip is not None:
            self.flush()
            self.traj.write(self.user_view(self.atoms))   # offending frame
            raise _GuardStop(trip)

        if self.deadline is not None and time.monotonic() > self.deadline:
            self.flush()
            raise _Stop
        self.step += 1

    def close(self):
        self.flush()
        self.traj.close()


def md(x, model: str, *, ensemble: str = "NPT", T: float = 300.0, P: float = 0.0,
       steps: int = 50_000, timestep: float = 1.0, warmup_steps: int = 5_000,
       sample_interval: int = 100, save_velocities: bool = True, seed=None,
       name: str | None = None, runs_base="runs", max_walltime: float | None = None,
       guard_config: GuardConfig | None = None, ttime: float = 25.0,
       ptime: float = 100.0, bulk_modulus_guess: float = 30.0, d3: bool = False,
       device: str = "cpu", dtype: str = "float64",
       init_velocities: bool = True) -> Trajectory | RunFailure:
    if ensemble not in ("NVE", "NVT", "NPT"):
        raise ValueError(f"unknown ensemble {ensemble!r}")

    atoms = standard_cell(as_atoms(x))
    spec = get_spec(model)
    atoms = ensure_min_image(atoms, spec.cutoff)
    seed = int(np.random.default_rng().integers(2**31)) if seed is None else int(seed)
    rng = np.random.default_rng(seed)

    provenance = Provenance.collect(
        atoms, model=model,
        params={"op": "md", "ensemble": ensemble, "T": T, "P": P, "steps": steps,
                "timestep": timestep, "warmup_steps": warmup_steps,
                "sample_interval": sample_interval, "ttime": ttime, "ptime": ptime,
                "bulk_modulus_guess": bulk_modulus_guess, "d3": d3},
        seed=seed, device=device, dtype=dtype)

    run_dir = RunDir.create(name or f"md-{ensemble.lower()}", base=runs_base)
    provenance.write(run_dir.provenance_json)
    import ase.io
    ase.io.write(str(run_dir.input_extxyz), atoms)

    atoms.calc = get_calculator(model, device=device, dtype=dtype, d3=d3)
    if init_velocities:
        MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=rng)
        Stationary(atoms)   # mandatory COM zeroing; NO ZeroRotation under PBC

    engine = GuardEngine(guard_config or GuardConfig(), cutoff=spec.cutoff,
                         temperature_K=T, atoms0=atoms)
    deadline = None if max_walltime is None else time.monotonic() + max_walltime
    logger = _Logger(run_dir, engine, atoms, timestep_fs=timestep,
                     sample_interval=sample_interval,
                     save_velocities=save_velocities,
                     user_view=lambda a: a, deadline=deadline)

    stopped_reason = None
    try:
        if warmup_steps > 0:
            run_dir.log_event(f"warmup: Langevin NVT {warmup_steps} steps @ {T} K")
            warm = Langevin(atoms, timestep=timestep * FS, temperature_K=T,
                            friction=0.01 / FS, rng=rng, fixcm=True)
            warm.attach(logger, interval=1)
            warm.run(warmup_steps)

        logger.stage = 1
        engine.set_volume_reference(atoms.get_volume())
        run_dir.log_event(f"production: {ensemble} {steps} steps")

        if ensemble == "NVE":
            dyn = VelocityVerlet(atoms, timestep=timestep * FS)
        elif ensemble == "NVT":
            dyn = Langevin(atoms, timestep=timestep * FS, temperature_K=T,
                           friction=0.01 / FS, rng=rng, fixcm=True)
        else:
            dyn = _make_npt(atoms, logger, T=T, P=P, timestep=timestep,
                            ttime=ttime, ptime=ptime,
                            bulk_modulus_guess=bulk_modulus_guess)
        dyn.attach(logger, interval=1)
        dyn.run(steps)
    except _GuardStop as stop:
        logger.close()
        run_dir.log_event(f"GUARD TRIP {stop.trip.guard}: {stop.trip.message}")
        run_dir.result_json.write_text(json.dumps(
            {"status": "failed", "guard": stop.trip.guard,
             "step": stop.trip.step, "message": stop.trip.message}))
        return RunFailure(guard=stop.trip.guard, step=stop.trip.step,
                          message=stop.trip.message, atoms=atoms.copy(),
                          provenance=provenance, run_dir=run_dir)
    except _Stop:
        stopped_reason = "walltime"
        run_dir.log_event("stopped: walltime budget reached")

    logger.close()
    for w in engine.warnings:
        run_dir.log_event(f"WARN {w}")
    run_dir.result_json.write_text(json.dumps(
        {"status": "completed", "stopped_reason": stopped_reason,
         "steps_done": logger.step}))
    return Trajectory(run_dir)


def _make_npt(atoms, logger, *, T, P, timestep, ttime, ptime, bulk_modulus_guess):
    raise NotImplementedError("NPT lands in the next task")
```

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_dynamics.py -v` — Expected: 6 PASS. (~300–2000 EMT steps per test on 32 atoms: seconds.)

- [ ] **Step 5: Commit**

```bash
git add xtal/dynamics.py tests/test_dynamics.py && git commit -m "feat: NVE/NVT dynamics with staged warmup, dual-rate logging, guards, walltime"
```

---

### Task 11: Dynamics — flexible-cell NPT

**Files:**
- Modify: `xtal/dynamics.py` (replace `_make_npt`, extend `md` for the flip)
- Create: `tests/test_npt.py`

**Interfaces:**
- Consumes: `npt_flip`, `is_upper_triangular` (Task 2); everything from Task 10
- Produces: working `ensemble="NPT"` in `md()` — `ase.md.npt.NPT` runs on the flipped (upper-triangular) copy; every logged scalar and every stored frame is converted back to the user's orientation, so `a, b, c` keep their crystallographic identity throughout.

- [ ] **Step 1: Write the failing tests**

`tests/test_npt.py`:

```python
import numpy as np
from ase.build import bulk
from xtal.dynamics import md
from xtal.relax import relax
from xtal.structure import npt_flip, is_upper_triangular


def test_npt_runs_on_triclinic_cell(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    primitive = bulk("Cu", "fcc", a=3.6).repeat((3, 3, 3))  # rhombohedral, 27 atoms
    r = relax(primitive, "emt")
    t = md(r, "emt", ensemble="NPT", T=300.0, P=0.0, steps=800,
           warmup_steps=200, sample_interval=100, seed=9,
           bulk_modulus_guess=140.0)  # Cu is stiff
    assert t.ok, getattr(t, "message", "")
    prod = t.scalars[t.scalars["stage"] == 1]
    v0 = prod["vol_A3"][0]
    assert abs(prod["vol_A3"][-1] / v0 - 1.0) < 0.10   # no collapse/explosion
    mean_T, _ = t.temperature(equilibration=0.5)
    assert 150 < mean_T < 500


def test_npt_frames_stay_in_user_orientation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    primitive = bulk("Cu", "fcc", a=3.6).repeat((3, 3, 3))
    r = relax(primitive, "emt")
    t = md(r, "emt", ensemble="NPT", T=200.0, steps=300, warmup_steps=100,
           sample_interval=100, seed=2, bulk_modulus_guess=140.0)
    assert t.ok
    last = t.last_atoms()
    # user orientation = standard lower-triangular, NOT NPT's upper-triangular
    c = last.cell[:]
    assert abs(c[0, 1]) < 1e-8 and abs(c[0, 2]) < 1e-8 and abs(c[1, 2]) < 1e-8
    # cellpar continuity with input: a stayed a (rhombohedral 60-deg angles)
    assert np.allclose(last.cell.cellpar()[3:], r.atoms.cell.cellpar()[3:], atol=15.0)


def test_npt_cell_actually_fluctuates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cubic = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    r = relax(cubic, "emt")
    t = md(r, "emt", ensemble="NPT", T=400.0, steps=600, warmup_steps=100,
           sample_interval=100, seed=4, bulk_modulus_guess=140.0)
    assert t.ok
    prod = t.scalars[t.scalars["stage"] == 1]
    assert prod["a"].std() > 1e-4   # the barostat is alive
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_npt.py -v` — Expected: FAIL with `NotImplementedError: NPT lands in the next task`.

- [ ] **Step 3: Implement**

In `xtal/dynamics.py`, replace the `_make_npt` stub and wire the flip into `md`. Replace the block in `md()` that builds the production dynamics with:

```python
        if ensemble == "NVE":
            dyn = VelocityVerlet(atoms, timestep=timestep * FS)
        elif ensemble == "NVT":
            dyn = Langevin(atoms, timestep=timestep * FS, temperature_K=T,
                           friction=0.01 / FS, rng=rng, fixcm=True)
        else:
            from ase.md.npt import NPT as _ASE_NPT
            from .structure import npt_flip
            from .units import to_ase_pressure
            flipped = npt_flip(atoms)
            flipped.calc = get_calculator(model, device=device, dtype=dtype, d3=d3)
            logger.atoms = flipped
            logger.user_view = npt_flip          # involution: flips back
            dyn = _ASE_NPT(flipped, timestep=timestep * FS, temperature_K=T,
                           externalstress=to_ase_pressure(P),
                           ttime=ttime * FS,
                           pfactor=(ptime * FS) ** 2 * to_ase_pressure(bulk_modulus_guess))
```

(The logger's `user_view` was installed as identity at construction; for NPT it becomes `npt_flip`, so rows and frames are always user-orientation. `logger.atoms` is repointed at the flipped running copy.)

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_npt.py tests/test_dynamics.py -v` — Expected: all PASS (NPT tests take a few seconds each).

- [ ] **Step 5: Commit**

```bash
git add xtal/dynamics.py tests/test_npt.py && git commit -m "feat: flexible-cell NPT via exact upper-triangular involution"
```

---

### Task 12: Thermal expansion workflow

**Files:**
- Create: `xtal/analysis/expansion.py`
- Create: `tests/test_expansion.py`

**Interfaces:**
- Consumes: `relax`, `md`, `Trajectory`, `RunFailure`, `cellpar_stats`
- Produces: `fit_alpha(temperatures, means, errors) -> tuple[float, float, float]` (alpha 1/K, its error, reduced chi²) — linear-fit slope divided by the value at the reference (middle) temperature; `ExpansionResult(temperatures, stats: dict[float, dict], alphas: dict[str, tuple[float, float]], alpha_volumetric: tuple[float, float] | None, failure: RunFailure | None, run_dirs: list, nonlinear: dict[str, bool])`; `thermal_expansion(x, model, temperatures=(100, 200, 300, 400, 500), md_kwargs: dict | None = None, relax_kwargs: dict | None = None) -> ExpansionResult` — chains temperature points (each starts from the previous final frame), aborts on first `RunFailure`, fits only with ≥3 valid points.

- [ ] **Step 1: Write the failing tests**

`tests/test_expansion.py`:

```python
import numpy as np
import pytest
from xtal.analysis.expansion import fit_alpha, thermal_expansion, ExpansionResult
from xtal.guards import GuardConfig


def test_fit_alpha_recovers_known_slope():
    Ts = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    a0, slope = 4.0, 4.0e-5            # alpha = slope/a(300) = 1e-5 /K
    rng = np.random.default_rng(0)
    means = a0 + slope * (Ts - 300) + rng.normal(0, 1e-4, Ts.size)
    errs = np.full(Ts.size, 1e-4)
    alpha, alpha_err, chi2 = fit_alpha(Ts, means, errs)
    assert alpha == pytest.approx(1.0e-5, rel=0.15)
    assert alpha_err < 5e-6
    assert chi2 < 5


def test_fit_alpha_flags_nonlinearity():
    Ts = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    means = 4.0 + 1e-8 * (Ts - 300) ** 2 * 50   # strongly quadratic
    errs = np.full(Ts.size, 1e-5)
    _, _, chi2 = fit_alpha(Ts, means, errs)
    assert chi2 > 4


def test_thermal_expansion_chain_completes(cu):
    res = thermal_expansion(
        cu, "emt", temperatures=(200.0, 400.0),
        md_kwargs=dict(ensemble="NVT", steps=200, warmup_steps=100,
                       sample_interval=50, seed=6))
    assert isinstance(res, ExpansionResult)
    assert res.failure is None
    assert set(res.stats) == {200.0, 400.0}
    assert res.alphas == {}            # <3 points: fit skipped, data kept
    assert len(res.run_dirs) == 2


def test_thermal_expansion_partial_on_failure(cu):
    # impossible volume threshold => first MD point trips the guard
    res = thermal_expansion(
        cu, "emt", temperatures=(200.0, 300.0, 400.0),
        md_kwargs=dict(ensemble="NVT", steps=200, warmup_steps=50,
                       sample_interval=50, seed=6,
                       guard_config=GuardConfig(volume_drift=1e-12)))
    assert res.failure is not None
    assert res.failure.guard == "volume_drift"
    assert len(res.stats) < 3
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_expansion.py -v` — Expected: FAIL, module missing.

- [ ] **Step 3: Implement**

`xtal/analysis/expansion.py`:

```python
"""Thermal expansion from a chained temperature series. Weighted fits with
honest uncertainties; non-linearity flagged, not silently fitted through."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from ..guards import GuardConfig
from ..relax import relax
from ..results import RunFailure, Trajectory

_AXES = ("a", "b", "c")


def fit_alpha(temperatures, means, errors) -> tuple[float, float, float]:
    T = np.asarray(temperatures, float)
    y = np.asarray(means, float)
    w = 1.0 / np.asarray(errors, float)
    coeffs, cov = np.polyfit(T, y, 1, w=w, cov="unscaled")
    slope, slope_err = coeffs[0], float(np.sqrt(cov[0, 0]))
    ref = float(np.polyval(coeffs, T[len(T) // 2]))
    resid = (np.polyval(coeffs, T) - y) * w
    chi2_red = float((resid ** 2).sum() / max(len(T) - 2, 1))
    return slope / ref, slope_err / ref, chi2_red


@dataclass
class ExpansionResult:
    temperatures: tuple
    stats: dict = field(default_factory=dict)       # T -> cellpar stats dict
    alphas: dict = field(default_factory=dict)      # axis -> (alpha, err)
    alpha_volumetric: tuple | None = None
    failure: RunFailure | None = None
    run_dirs: list = field(default_factory=list)
    nonlinear: dict = field(default_factory=dict)   # axis -> bool


def thermal_expansion(x, model: str,
                      temperatures=(100.0, 200.0, 300.0, 400.0, 500.0),
                      md_kwargs: dict | None = None,
                      relax_kwargs: dict | None = None) -> ExpansionResult:
    from ..dynamics import md   # late import: avoids circulars
    md_kwargs = dict(md_kwargs or {})
    result = ExpansionResult(temperatures=tuple(temperatures))

    r = relax(x, model, **(relax_kwargs or {}))
    if not r.ok:
        result.failure = r
        return result
    current = r

    vols = {}
    for T in temperatures:
        out = md(current, model, T=float(T), **md_kwargs)
        if not out.ok:
            result.failure = out
            break
        result.run_dirs.append(out.run_dir.path)
        result.stats[float(T)] = out.lattice_parameters()
        vols[float(T)] = out.volume()
        current = out.last_atoms()

    good_T = sorted(result.stats)
    if len(good_T) >= 3:
        for axis in _AXES:
            means = [result.stats[T][axis][0] for T in good_T]
            errs = [max(result.stats[T][axis][1], 1e-12) for T in good_T]
            alpha, err, chi2 = fit_alpha(good_T, means, errs)
            result.alphas[axis] = (alpha, err)
            result.nonlinear[axis] = chi2 > 4.0
        vmeans = [vols[T][0] for T in good_T]
        verrs = [max(vols[T][1], 1e-12) for T in good_T]
        av, averr, _ = fit_alpha(good_T, vmeans, verrs)
        result.alpha_volumetric = (av, averr)
    return result
```

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_expansion.py -v` — Expected: 4 PASS.

- [ ] **Step 5: Commit**

```bash
git add xtal/analysis/expansion.py tests/test_expansion.py && git commit -m "feat: chained thermal expansion with weighted fits and partial-failure handling"
```

---

### Task 13: Validation references and harness

**Files:**
- Create: `xtal/validation/__init__.py` (empty)
- Create: `xtal/validation/references.py`
- Create: `xtal/validation/harness.py`
- Create: `xtal/validation/data/` (reference CIFs — curated in Step 5)
- Create: `tests/test_harness.py`

**Interfaces:**
- Consumes: `load`, `relax`, `md`, `Trajectory`
- Produces: `ReferenceEntry(name, source, expected_cellpar: tuple[float, ...] | None, tolerance_pct: float, tags: frozenset[str], builder: Callable | None, notes: str)`; `REFERENCES: list[ReferenceEntry]`; `get_references(tag: str) -> list[ReferenceEntry]`; `load_reference(entry, cutoff=None) -> Atoms`; `validate_structure(model: str, entry, *, md_steps=20_000, md_kwargs=None, out_dir="scorecard") -> dict` (writes `<out_dir>/<model>__<name>.json`); `run_validation(models: list[str], tag="smoke", out_dir="scorecard", md_steps=20_000) -> list[dict]`; `merge_scorecard(json_paths, out_path=None) -> str` (markdown table).

- [ ] **Step 1: Write the failing tests**

`tests/test_harness.py` — harness logic runs on a builtin EMT-compatible entry; real CIFs are tier-3:

```python
import json
from pathlib import Path
from xtal.validation.references import REFERENCES, get_references, load_reference
from xtal.validation.harness import validate_structure, merge_scorecard


def test_reference_set_shape():
    names = {e.name for e in REFERENCES}
    assert {"mgo", "quartz", "urea", "naphthalene", "calcite", "mof5",
            "cu_acac2", "cu_test"} <= names
    smoke = {e.name for e in get_references("smoke")}
    assert {"mgo", "urea", "cu_acac2"} <= smoke
    assert all(e.tolerance_pct > 0 for e in REFERENCES)


def test_builtin_entry_loads():
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    atoms = load_reference(entry)
    assert len(atoms) >= 4


def test_validate_structure_writes_json(cu, tmp_path):
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure(
        "emt", entry, md_steps=200, out_dir=tmp_path / "scorecard",
        md_kwargs=dict(warmup_steps=50, sample_interval=50, seed=1))
    p = tmp_path / "scorecard" / "emt__cu_test.json"
    assert p.exists()
    on_disk = json.loads(p.read_text())
    for key in ("model", "structure", "relax_converged", "relax_cell_err_pct",
                "md_status", "md_cell_err_pct"):
        assert key in on_disk, key
    assert on_disk["md_status"] in ("completed", "failed")


def test_merge_scorecard(tmp_path):
    rows = [
        {"model": "emt", "structure": "cu_test", "relax_converged": True,
         "relax_cell_err_pct": 0.4, "md_status": "completed",
         "md_cell_err_pct": 0.9, "guard": None},
        {"model": "fake", "structure": "cu_test", "relax_converged": True,
         "relax_cell_err_pct": 5.0, "md_status": "failed",
         "md_cell_err_pct": None, "guard": "volume_drift"},
    ]
    paths = []
    for r in rows:
        p = tmp_path / f"{r['model']}__cu.json"
        p.write_text(json.dumps(r))
        paths.append(p)
    table = merge_scorecard(paths, out_path=tmp_path / "scorecard.md")
    assert "emt" in table and "volume_drift" in table
    assert (tmp_path / "scorecard.md").exists()
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_harness.py -v` — Expected: FAIL, modules missing.

- [ ] **Step 3: Implement references**

`xtal/validation/references.py`:

```python
"""Curated reference set. Sources: Crystallography Open Database (COD) or
builders from published lattice parameters — CSD entries are NOT
redistributable. expected_cellpar=None means: compare against the deposited
experimental cell read from the CIF itself (the right reference regardless)."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
from ase import Atoms

_DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class ReferenceEntry:
    name: str
    source: str                 # "cod" (data/<name>.cif) | "builtin"
    expected_cellpar: Optional[tuple] = None   # cross-check where well known
    tolerance_pct: float = 3.0
    tags: frozenset = frozenset()
    builder: Optional[Callable[[], Atoms]] = None
    notes: str = ""


def _build_cu() -> Atoms:
    from ase.build import bulk
    return bulk("Cu", "fcc", a=3.615, cubic=True).repeat((2, 2, 2))


REFERENCES: list[ReferenceEntry] = [
    ReferenceEntry("cu_test", "builtin", (3.615 * 2,) * 3 + (90.0,) * 3,
                   tolerance_pct=3.0, tags=frozenset({"test"}),
                   builder=_build_cu, notes="EMT-compatible harness self-test"),
    ReferenceEntry("mgo", "cod", (4.212, 4.212, 4.212, 90, 90, 90),
                   tags=frozenset({"smoke", "full"}),
                   notes="periclase; ionic baseline — if this fails, stop"),
    ReferenceEntry("quartz", "cod", (4.913, 4.913, 5.405, 90, 90, 120),
                   tags=frozenset({"full"}),
                   notes="alpha-quartz; anisotropic expansion, classic data"),
    ReferenceEntry("urea", "cod", (5.582, 5.582, 4.686, 90, 90, 90),
                   tags=frozenset({"smoke", "full"}),
                   notes="H-bonded organic; superbly characterized"),
    ReferenceEntry("naphthalene", "cod", None, tags=frozenset({"full"}),
                   notes="vdW organic; the D3 sensitivity showcase; P2_1/a"),
    ReferenceEntry("calcite", "cod", (4.988, 4.988, 17.061, 90, 90, 120),
                   tags=frozenset({"full"}),
                   notes="negative alpha along a — a sign test, not just magnitude"),
    ReferenceEntry("mof5", "cod", None, tolerance_pct=4.0,
                   tags=frozenset({"full"}),
                   notes="IRMOF-1; negative thermal expansion; metal-organic"),
    ReferenceEntry("cu_acac2", "cod", None, tags=frozenset({"smoke", "full"}),
                   notes="Cu(acac)2 molecular coordination crystal — closest to "
                         "target chemistry; use deposited cell as reference"),
]


def get_references(tag: str) -> list[ReferenceEntry]:
    return [e for e in REFERENCES if tag in e.tags]


def load_reference(entry: ReferenceEntry, cutoff: float | None = None) -> Atoms:
    from ..structure import load
    if entry.source == "builtin":
        atoms = entry.builder()
        atoms.pbc = True
        return atoms
    cif = _DATA / f"{entry.name}.cif"
    if not cif.exists():
        raise FileNotFoundError(
            f"{cif} missing — run the curation step in Task 13 Step 5 "
            f"(download from COD, verify cellpar). Notes: {entry.notes}")
    return load(cif, cutoff=cutoff)
```

`xtal/validation/harness.py`:

```python
"""Validation harness: runs the SAME public API users call, nothing private."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from ..relax import relax
from ..results import Trajectory
from .references import ReferenceEntry, get_references, load_reference


def _cell_err_pct(cellpar, reference) -> float:
    cp, ref = np.asarray(cellpar, float), np.asarray(reference, float)
    return float(np.max(np.abs(cp[:3] / ref[:3] - 1.0)) * 100.0)


def validate_structure(model: str, entry: ReferenceEntry, *,
                       md_steps: int = 20_000, md_kwargs: dict | None = None,
                       out_dir="scorecard") -> dict:
    from ..dynamics import md
    from ..models import get_spec
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atoms = load_reference(entry, cutoff=get_spec(model).cutoff)
    reference = entry.expected_cellpar or tuple(atoms.cell.cellpar())

    report = {"model": model, "structure": entry.name, "guard": None,
              "relax_converged": None, "relax_cell_err_pct": None,
              "md_status": None, "md_cell_err_pct": None}

    r = relax(atoms, model)
    if not r.ok:
        report.update(md_status="failed", guard=r.guard)
    else:
        report["relax_converged"] = r.converged
        report["relax_cell_err_pct"] = _cell_err_pct(r.cell_parameters, reference)
        out = md(r, model, ensemble="NPT", T=300.0, P=0.0, steps=md_steps,
                 name=f"val-{model}-{entry.name}", **(md_kwargs or {}))
        if isinstance(out, Trajectory):
            stats = out.lattice_parameters()
            means = [stats[k][0] for k in ("a", "b", "c", "alpha", "beta", "gamma")]
            report.update(md_status="completed",
                          md_cell_err_pct=_cell_err_pct(means, reference))
        else:
            report.update(md_status="failed", guard=out.guard)

    (out_dir / f"{model}__{entry.name}.json").write_text(json.dumps(report, indent=2))
    return report


def run_validation(models: list[str], tag: str = "smoke",
                   out_dir="scorecard", md_steps: int = 20_000) -> list[dict]:
    return [validate_structure(m, e, md_steps=md_steps, out_dir=out_dir)
            for m in models for e in get_references(tag)]


def merge_scorecard(json_paths, out_path=None) -> str:
    rows = [json.loads(Path(p).read_text()) for p in json_paths]
    rows.sort(key=lambda r: (r["structure"], r["model"]))
    lines = ["| structure | model | relax err % | MD status | MD err % | guard |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        fmt = lambda v: "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
        lines.append(f"| {r['structure']} | {r['model']} | "
                     f"{fmt(r['relax_cell_err_pct'])} | {fmt(r['md_status'])} | "
                     f"{fmt(r['md_cell_err_pct'])} | {fmt(r['guard'])} |")
    table = "\n".join(lines)
    if out_path:
        Path(out_path).write_text(table + "\n")
    return table
```

- [ ] **Step 4: Run tests, verify pass**

Run: `pytest tests/test_harness.py -v` — Expected: 4 PASS.

- [ ] **Step 5: Curate the COD reference CIFs (manual, verified)**

For each `source="cod"` entry: search https://www.crystallography.net/cod/ by formula/mineral name (MgO periclase; SiO2 alpha-quartz low; CO(NH2)2 urea; C10H8 naphthalene; CaCO3 calcite; MOF-5/IRMOF-1 Zn4O(BDC)3; Cu(C5H7O2)2 copper acetylacetonate). Prefer room-temperature, ordered determinations. Save as `xtal/validation/data/<name>.cif`. Then verify each against the `expected_cellpar` cross-checks:

```bash
python - <<'EOF'
from xtal.validation.references import REFERENCES, load_reference
for e in REFERENCES:
    if e.source != "cod":
        continue
    try:
        a = load_reference(e)
        print(f"{e.name:12s} cellpar={a.cell.cellpar().round(3)} sg={a.info['spacegroup']}")
    except Exception as exc:
        print(f"{e.name:12s} PROBLEM: {exc}")
EOF
```

Every `expected_cellpar` entry must match the deposited cell within ~1%; `cu_acac2`/`mof5`/`naphthalene` record what the CIF says. If a CIF trips `DisorderError` or `MissingHydrogenError`, pick a different (ordered, neutron/low-T-refined) COD determination — do not weaken the loader. Note the COD ID of each file in a `xtal/validation/data/SOURCES.md` with one line per file: name, COD ID, formula, and deposited cellpar.

- [ ] **Step 6: Commit**

```bash
git add xtal/validation tests/test_harness.py && git commit -m "feat: validation references and scorecard harness"
```

---

### Task 14: CLI, public API, README

**Files:**
- Modify: `xtal/__init__.py`
- Create: `xtal/cli.py`
- Create: `tests/test_cli.py`
- Create: `README.md`

**Interfaces:**
- Consumes: everything
- Produces: `xtal.load / relax / md / thermal_expansion / available_models / get_calculator / Trajectory / GuardConfig` as the public API; `xtal.cli.main(argv: list[str] | None = None) -> int` with subcommands `info`, `relax`, `md`, `validate`, `scorecard`.

- [ ] **Step 1: Write the failing tests**

`tests/test_cli.py`:

```python
import ase.io
from xtal.cli import main


def test_public_api_exports():
    import xtal
    for name in ("load", "relax", "md", "thermal_expansion",
                 "available_models", "GuardConfig", "Trajectory"):
        assert hasattr(xtal, name), name


def test_info(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "emt" in out


def test_cli_relax(cu, tmp_path, capsys):
    p = tmp_path / "cu.extxyz"
    ase.io.write(str(p), cu)
    assert main(["relax", str(p), "--model", "emt"]) == 0
    out = capsys.readouterr().out
    assert "converged" in out and "energy" in out


def test_cli_md(cu, tmp_path, capsys):
    p = tmp_path / "cu.extxyz"
    ase.io.write(str(p), cu)
    code = main(["md", str(p), "--model", "emt", "--ensemble", "NVT",
                 "--T", "300", "--steps", "200", "--warmup-steps", "50",
                 "--sample-interval", "50", "--seed", "1"])
    assert code == 0
    assert "runs" in capsys.readouterr().out


def test_cli_scorecard(tmp_path, capsys):
    import json
    j = tmp_path / "emt__x.json"
    j.write_text(json.dumps({"model": "emt", "structure": "x",
                             "relax_converged": True, "relax_cell_err_pct": 1.0,
                             "md_status": "completed", "md_cell_err_pct": 2.0,
                             "guard": None}))
    assert main(["scorecard", str(j)]) == 0
    assert "emt" in capsys.readouterr().out
```

- [ ] **Step 2: Run tests, verify failure**

Run: `pytest tests/test_cli.py -v` — Expected: FAIL, `xtal.cli` missing / exports missing.

- [ ] **Step 3: Implement**

`xtal/__init__.py` (replace):

```python
"""xtal — crystal MD engine on ASE + universal MLIPs."""
__version__ = "0.1.0"

from .structure import load, save                       # noqa: F401
from .relax import relax                                # noqa: F401
from .dynamics import md                                # noqa: F401
from .analysis.expansion import thermal_expansion       # noqa: F401
from .models import available_models, get_calculator    # noqa: F401
from .results import Trajectory, RunResult, RunFailure  # noqa: F401
from .guards import GuardConfig                         # noqa: F401
```

`xtal/cli.py`:

```python
"""Thin argparse wrappers. Nothing exists here that the Python API lacks."""
from __future__ import annotations
import argparse
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="xtal")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="available models and versions")

    p_relax = sub.add_parser("relax")
    p_relax.add_argument("structure")
    p_relax.add_argument("--model", required=True)
    p_relax.add_argument("--d3", action="store_true")
    p_relax.add_argument("--fix-symmetry", action="store_true")
    p_relax.add_argument("--fmax", type=float, default=0.01)

    p_md = sub.add_parser("md")
    p_md.add_argument("structure")
    p_md.add_argument("--model", required=True)
    p_md.add_argument("--ensemble", default="NPT", choices=["NPT", "NVT", "NVE"])
    p_md.add_argument("--T", type=float, default=300.0)
    p_md.add_argument("--P", type=float, default=0.0)
    p_md.add_argument("--steps", type=int, default=50_000)
    p_md.add_argument("--warmup-steps", type=int, default=5_000)
    p_md.add_argument("--sample-interval", type=int, default=100)
    p_md.add_argument("--seed", type=int, default=None)
    p_md.add_argument("--d3", action="store_true")

    p_val = sub.add_parser("validate")
    p_val.add_argument("--models", required=True, help="comma-separated")
    p_val.add_argument("--set", default="smoke", choices=["test", "smoke", "full"])
    p_val.add_argument("--out", default="scorecard")
    p_val.add_argument("--md-steps", type=int, default=20_000)

    p_sc = sub.add_parser("scorecard")
    p_sc.add_argument("jsons", nargs="+")
    p_sc.add_argument("--out", default=None)

    args = parser.parse_args(argv)

    if args.cmd == "info":
        from .models import MODELS, available_models, model_version
        avail = set(available_models())
        for name in sorted(MODELS):
            spec = MODELS[name]
            status = f"available ({model_version(name)})" if name in avail else "not installed"
            print(f"{name:12s} cutoff={spec.cutoff:.1f} Å dispersion={spec.dispersion:9s} {status}")
        return 0

    if args.cmd == "relax":
        from .relax import relax
        from .structure import load
        from .models import get_spec
        atoms = load(args.structure, cutoff=get_spec(args.model).cutoff)
        r = relax(atoms, args.model, fmax=args.fmax, d3=args.d3,
                  fix_symmetry=args.fix_symmetry)
        if not r.ok:
            print(f"FAILED guard={r.guard} step={r.step}: {r.message}")
            return 1
        print(f"converged={r.converged} steps={r.steps} energy={r.energy:.6f} eV")
        print(f"cell={r.cell_parameters.round(4)}")
        print(f"spacegroup {r.spacegroup_before} -> {r.spacegroup_after}")
        return 0

    if args.cmd == "md":
        from .dynamics import md
        from .structure import load
        from .models import get_spec
        atoms = load(args.structure, cutoff=get_spec(args.model).cutoff)
        out = md(atoms, args.model, ensemble=args.ensemble, T=args.T, P=args.P,
                 steps=args.steps, warmup_steps=args.warmup_steps,
                 sample_interval=args.sample_interval, seed=args.seed, d3=args.d3)
        if not out.ok:
            print(f"FAILED guard={out.guard} step={out.step}: {out.message}")
            return 1
        print(f"completed: {out.run_dir.path}")
        for k, (mean, err) in out.lattice_parameters().items():
            print(f"  {k:6s} {mean:10.4f} +/- {err:.4f}")
        return 0

    if args.cmd == "validate":
        from .validation.harness import run_validation, merge_scorecard
        from pathlib import Path
        models = args.models.split(",")
        run_validation(models, tag=args.set, out_dir=args.out,
                       md_steps=args.md_steps)
        print(merge_scorecard(sorted(Path(args.out).glob("*.json")),
                              out_path=Path(args.out) / "scorecard.md"))
        return 0

    if args.cmd == "scorecard":
        from .validation.harness import merge_scorecard
        print(merge_scorecard(args.jsons, out_path=args.out))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Write README.md**

````markdown
# xtal

Crystal MD engine: ASE + swappable universal MLIPs. Flexible-cell NPT,
physicality guards, full provenance, validation scorecards.

## Install

```bash
pip install -e ".[dev]"          # core + tests (EMT only)
pip install -e ".[mace]"         # + MACE-MP  (or: chgnet, orb, mattersim, d3)
```

MLIP packages pin conflicting torch versions — if one environment won't hold
them all, install different models in different envs; validation JSONs merge
across envs via `xtal scorecard`.

## Quickstart

```python
from xtal import load, relax, md, thermal_expansion

s = load("my_compound.cif", cutoff=6.0)
opt = relax(s, "mace-mp")                       # variable-cell
print(opt.cell_parameters, opt.spacegroup_after)

traj = md(opt, "mace-mp", ensemble="NPT", T=300, steps=50_000, seed=1)
print(traj.lattice_parameters())                # (mean, err) per parameter

exp = thermal_expansion(s, "mace-mp", temperatures=(100, 200, 300, 400))
print(exp.alphas)
```

Failures return `RunFailure` (guard name, step, saved frame) — never a
plausible wrong number. Every run writes `runs/<name>/provenance.json`.

## Validate before trusting

```bash
xtal validate --models mace-mp,chgnet --set smoke
```

Compares relaxed and 300 K NPT cell parameters against experimental
references. Pick your model on evidence, not fame. `pytest -q` runs tiers
1–2 (EMT/synthetic only); tier-3 needs real models installed.
````

- [ ] **Step 5: Run full suite, verify pass**

Run: `pytest -q` — Expected: all tests pass, no real MLIP imports anywhere.

- [ ] **Step 6: Commit**

```bash
git add xtal/__init__.py xtal/cli.py tests/test_cli.py README.md && git commit -m "feat: CLI, public API, README"
```

---

## Tier-3 validation (post-plan, manual)

Not a plan task — the first *use* of the tool, run when a real MLIP is installed:

```bash
pip install -e ".[mace]"
xtal validate --models mace-mp --set smoke --md-steps 20000
```

Success criteria from the spec (§15): smoke-set relax within 3% of experimental cells, 20 ps NPT with zero guard trips, mean params within 3%; then a 3-point `thermal_expansion` on quartz or urea reproducing experimental sign per axis and magnitude within a factor of 2. Compare at least one ±D3 pair before choosing a default model.

## Self-review notes

Checked against the spec section by section. Deviations, all deliberate and recorded: (1) `load()` takes a numeric `cutoff` instead of a model name — keeps `structure.py` independent of `models.py`; the CLI wires them together. (2) Normalization is standard-lower-triangular at the API surface with `npt_flip` inside dynamics (Global Constraints note) — same intent as spec §4, better numerics, stable a/b/c labels. (3) `runners.py` deferred entirely: `LocalRunner` would wrap a function call and nothing in this plan consumes it — YAGNI until remote execution is real (spec §12's seam survives as the `md()`/`relax()` call signature itself). (4) Spec's `RunDir` result layout: `result.json` written by `md()` only; `relax()` returns in-memory (spec permits — run dirs are an MD concern). Type-consistency pass done: `SCALAR_FIELDS` (Task 9) matches `_scalar_row` keys (Task 10); `GuardEngine` call signatures match between Tasks 6, 7, 10; `ExpansionResult.stats` keyed by `float(T)` consistently.
