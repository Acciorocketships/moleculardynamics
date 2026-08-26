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


#: What a model's `checkpoint` says when the factory pins nothing and takes
#: whatever weights the installed package defaults to. Spec section 6 wants
#: a checkpoint identifier in provenance; this is the honest answer for a
#: factory that does not choose one, and it flags the gap rather than
#: inventing a version string the code never asked for.
UNPINNED = "package default (unpinned)"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    cutoff: float          # Å — feeds min-image checks
    dispersion: str        # "none" | "built-in"
    requires: str          # importable module that must exist
    make: Callable         # make(device: str, dtype: str) -> ase Calculator
    distribution: str = ""  # PyPI distribution name; defaults to requires if empty
    # Checkpoint identifier for provenance (spec section 6). Either the
    # exact identifier this spec's factory requests, or UNPINNED when it
    # asks for nothing and inherits the package's default weights.
    checkpoint: str = UNPINNED
    # Whether `make` actually THREADS the requested dtype into the
    # calculator. Three of the four MLIP factories below accept the
    # parameter and drop it, so recording the request as if it were the
    # effective precision put a falsehood in provenance (a CHGNet run
    # recorded "float64" whatever it really ran in). results.Provenance
    # reads this to record the effective value instead. Anti-drift check:
    # tests/test_models.py::test_dtype_declaration_matches_what_the_
    # factory_actually_does.
    honors_dtype: bool = False


#: mace-mp's checkpoint, referenced by both the factory and its ModelSpec so
#: the recorded identifier cannot drift from the weights actually loaded.
#: It used to be a bare model="medium" literal inside the factory, recorded
#: nowhere.
MACE_MP_CHECKPOINT = "medium"


def _make_emt(device: str, dtype: str):
    from ase.calculators.emt import EMT
    return EMT()


def _make_mace_mp(device: str, dtype: str):
    from mace.calculators import mace_mp
    return mace_mp(model=MACE_MP_CHECKPOINT, device=device, default_dtype=dtype)


def _make_chgnet(device: str, dtype: str):
    from chgnet.model.dynamics import CHGNetCalculator
    return CHGNetCalculator(use_device=device)


def _make_orb(device: str, dtype: str):
    # NOTE: the calculator lives under .inference. as of orb-models 0.7.0, and
    # the checkpoint entry point is orb_v3_conservative_20_omat -- the variant
    # MOFSimBench benchmarks. The previous import path
    # (orb_models.forcefield.calculator) and factory name (pretrained.orb_v3)
    # never existed in a released version; this factory had never been
    # executed, which is exactly how it stayed broken.
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator
    # The pretrained entry point returns (model, atoms_adapter); ORBCalculator
    # requires both.
    model, adapter = pretrained.orb_v3_conservative_20_omat(device=device)
    return ORBCalculator(model, adapter, device=device)


def _make_mattersim(device: str, dtype: str):
    from mattersim.forcefield import MatterSimCalculator
    return MatterSimCalculator(device=device)


MODELS: dict[str, ModelSpec] = {}


def register(spec: ModelSpec) -> None:
    MODELS[spec.name] = spec


for _spec in (
    # honors_dtype is a statement about each factory above, checked against
    # the factory source by test_dtype_declaration_matches_what_the_factory_
    # actually_does. Only mace_mp takes a precision argument
    # (default_dtype); CHGNetCalculator, ORBCalculator and
    # MatterSimCalculator are constructed with device only. EMT is an
    # analytic numpy potential with no precision knob at all.
    ModelSpec("emt", 5.0, "none", "ase", _make_emt, distribution="ase",
              checkpoint="n/a (analytic potential)"),
    ModelSpec("mace-mp", 6.0, "none", "mace", _make_mace_mp,
              distribution="mace-torch", checkpoint=MACE_MP_CHECKPOINT,
              honors_dtype=True),
    ModelSpec("chgnet", 6.0, "none", "chgnet", _make_chgnet, distribution="chgnet"),
    ModelSpec("orb-v3", 6.0, "none", "orb_models", _make_orb, distribution="orb-models"),
    ModelSpec("mattersim", 5.0, "none", "mattersim", _make_mattersim, distribution="mattersim"),
):
    register(_spec)


def get_spec(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        raise UnknownModelError(f"unknown model {name!r}; known: {sorted(MODELS)}") from None


def verify_model(name: str, *, device: str = "cpu", dtype: str = "float32") -> str:
    """Actually construct the calculator. Returns "" on success, else the error.

    available_models() only checks that the package IMPORTS. That is not the
    same as the factory working: orb-v3 was reported available for the whole
    life of this project while `_make_orb` referenced an import path and a
    factory name that never existed in any released orb-models -- because no
    test and no code path had ever executed a real factory. This is the check
    that would have caught it. It is separate from available_models() because
    constructing a calculator downloads model weights and takes real time.
    """
    try:
        get_calculator(name, device=device, dtype=dtype)
        return ""
    except Exception as exc:                      # noqa: BLE001 -- report anything
        return f"{type(exc).__name__}: {exc}"


def available_models() -> list[str]:
    return sorted(n for n, s in MODELS.items()
                  if importlib.util.find_spec(s.requires) is not None)


def model_version(name: str) -> str:
    spec = get_spec(name)
    dist_name = spec.distribution if spec.distribution else spec.requires
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def get_calculator(name: str, *, device: str = "cpu", dtype: str = "float64",
                   d3: bool = False, d3_cutoff: float = 40.0,
                   d3_cnthr: float = 25.0):
    spec = get_spec(name)
    if d3 and spec.dispersion == "built-in":
        raise DispersionError(
            f"{name} was trained with dispersion included; adding D3 would "
            "double-count vdW. Use d3=False.")
    calc = spec.make(device=device, dtype=dtype)
    if d3:
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        from ase.calculators.mixing import SumCalculator
        from ase.units import Bohr
        # torch-dftd defaults to a 95 bohr (50 A) dispersion cutoff. Measured on
        # a 696-atom Cu(acac)2 supercell, that costs 43.7 s/eval -- 13x MACE-MP
        # itself, turning a 2-hour NPT run into 29 hours. Dispersion is an r^-6
        # interaction and is long converged well before 50 A:
        #
        #   cutoff   E_disp        s/eval   error vs 50 A
        #   50.3 A   -48.99008 eV   43.70   --
        #   21.2 A   -48.89607 eV    0.94   +0.135 meV/atom
        #   15.9 A   -48.74653 eV    0.38   +0.350 meV/atom
        #
        # 21.2 A is 46x faster for a truncation error ~200x below MACE-MP's own
        # ~20-33 meV/atom accuracy on MOF-like systems -- far under the noise
        # floor of the model it corrects. Override for a convergence study.
        calc = SumCalculator([calc, TorchDFTD3Calculator(
            device=device, damping="bj",
            cutoff=d3_cutoff * Bohr, cnthr=d3_cnthr * Bohr)])
    return calc
