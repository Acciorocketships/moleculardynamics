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
