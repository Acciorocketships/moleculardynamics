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
