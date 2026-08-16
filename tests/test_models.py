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
                       requires="ase", make=lambda device, dtype: None,
                       distribution="ase"))
    with pytest.raises(DispersionError):
        get_calculator("fake-d3", d3=True)


def test_model_version_reports_something():
    assert isinstance(model_version("emt"), str) and model_version("emt")


def test_mace_mp_distribution_is_mace_torch():
    assert MODELS["mace-mp"].distribution == "mace-torch"


def test_all_registered_models_have_distribution():
    for name, spec in MODELS.items():
        assert spec.distribution, (
            f"model {name!r} must have non-empty distribution; "
            "either explicit or inherited from requires")


def test_model_version_returns_unknown_for_uninstalled_model():
    register(ModelSpec(name="fake-uninstalled", cutoff=5.0, dispersion="none",
                       requires="this_package_does_not_exist",
                       make=lambda device, dtype: None,
                       distribution="this-package-does-not-exist"))
    result = model_version("fake-uninstalled")
    assert result == "unknown"
    assert isinstance(result, str)


def test_d3_check_runs_before_make():
    """D3 guard must refusal before calling make(), not after."""
    register(ModelSpec(name="fake-fails-on-make", cutoff=5.0, dispersion="built-in",
                       requires="ase",
                       make=lambda device, dtype: (_ for _ in ()).throw(
                           RuntimeError("make must not run")),
                       distribution="ase"))
    with pytest.raises(DispersionError):
        get_calculator("fake-fails-on-make", d3=True)


# -- L3: provenance recorded a dtype three of four MLIP factories ignore ----
#
# results.py wrote "dtype": dtype unconditionally, so a CHGNet run recorded
# "float64" regardless of the precision actually used -- provenance stating
# a falsehood. Only mace-mp threads the parameter through; chgnet, orb-v3
# and mattersim accept it and drop it on the floor.
def test_model_specs_declare_whether_they_honor_dtype():
    assert get_spec("mace-mp").honors_dtype is True
    for name in ("emt", "chgnet", "orb-v3", "mattersim"):
        assert get_spec(name).honors_dtype is False, name


def test_dtype_declaration_matches_what_the_factory_actually_does():
    """Anti-drift: the declaration is only useful if it tracks the code.
    A factory that claims to honor dtype must mention it somewhere in its
    body; one that claims not to must not (accepting the parameter in the
    signature and ignoring it is exactly the situation being recorded)."""
    import inspect
    for name in ("emt", "mace-mp", "chgnet", "orb-v3", "mattersim"):
        spec = get_spec(name)
        src = inspect.getsource(spec.make)
        body = src.split("\n", 1)[1]          # drop the def line (signature)
        uses = "dtype" in body
        assert uses == spec.honors_dtype, (
            f"{name}: honors_dtype={spec.honors_dtype} but factory body "
            f"{'uses' if uses else 'never mentions'} dtype")


def test_every_model_records_a_checkpoint_identifier():
    """Spec section 6 requires the registry to record a checkpoint
    identifier for provenance. mace-mp's was hardcoded as model="medium"
    inside the factory and recorded nowhere."""
    for name in MODELS:
        assert get_spec(name).checkpoint, name
    assert get_spec("mace-mp").checkpoint == "medium"
