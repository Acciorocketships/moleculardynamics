import numpy as np
import pytest
from ase.calculators.emt import EMT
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


def test_ok_flag_is_immutable(cu):
    """Test that ok flag cannot be overwritten on RunResult."""
    p = Provenance.collect(cu, model="emt", params={}, seed=0, device="cpu", dtype="float64")
    result = RunResult(atoms=cu, energy=-1.0, forces=np.zeros((len(cu), 3)),
                      stress_gpa=np.zeros(6), converged=True, steps=5,
                      spacegroup_before="Fm-3m (225)", spacegroup_after="Fm-3m (225)",
                      provenance=p)
    with pytest.raises(AttributeError):
        result.ok = False


def test_ok_flag_not_in_init(cu):
    """Test that ok cannot be passed to RunResult constructor."""
    p = Provenance.collect(cu, model="emt", params={}, seed=0, device="cpu", dtype="float64")
    with pytest.raises(TypeError):
        RunResult(atoms=cu, energy=-1.0, forces=np.zeros((len(cu), 3)),
                 stress_gpa=np.zeros(6), converged=True, steps=5,
                 spacegroup_before="Fm-3m (225)", spacegroup_after="Fm-3m (225)",
                 provenance=p, ok=True)


def test_ok_flag_immutable_on_failure(cu):
    """Test that ok flag cannot be overwritten on RunFailure."""
    p = Provenance.collect(cu, model="emt", params={}, seed=0, device="cpu", dtype="float64")
    failure = RunFailure(guard="volume_drift", step=120, message="V blew up",
                        atoms=cu, provenance=p)
    with pytest.raises(AttributeError):
        failure.ok = True


def test_structure_hash_ignores_calculator(cu):
    """Test that structure hash is unchanged after adding calculator results."""
    p1 = Provenance.collect(cu, model="emt", params={}, seed=0, device="cpu", dtype="float64")

    cu_with_calc = cu.copy()
    cu_with_calc.calc = EMT()
    cu_with_calc.get_potential_energy()
    cu_with_calc.get_forces()

    p2 = Provenance.collect(cu_with_calc, model="emt", params={}, seed=0, device="cpu", dtype="float64")

    assert p1.to_dict()["input_hash"] == p2.to_dict()["input_hash"]


def test_params_coercion_numpy_scalars(cu):
    """Test that numpy scalars are properly coerced in params."""
    params = {
        "temp_int": np.int64(100),
        "temp_float": np.float64(300.5),
        "regular_int": 100,
        "regular_float": 300.5,
        "none_val": None,
    }
    p = Provenance.collect(cu, model="emt", params=params, seed=0, device="cpu", dtype="float64")
    d = p.to_dict()

    assert d["params"]["temp_int"] == 100
    assert d["params"]["temp_float"] == 300.5
    assert isinstance(d["params"]["temp_int"], int)
    assert isinstance(d["params"]["temp_float"], float)


def test_params_coercion_arrays_and_tuples(cu):
    """Test that arrays and tuples are properly coerced to lists."""
    params = {
        "array": np.array([1.0, 2.0, 3.0]),
        "tuple": (1.0, 2.0, 3.0),
        "nested_tuple": (1, (2.0, 3.0)),
    }
    p = Provenance.collect(cu, model="emt", params=params, seed=0, device="cpu", dtype="float64")
    d = p.to_dict()

    assert d["params"]["array"] == [1.0, 2.0, 3.0]
    assert d["params"]["tuple"] == [1.0, 2.0, 3.0]
    assert d["params"]["nested_tuple"] == [1, [2.0, 3.0]]


def test_provenance_to_dict_deep_copy(cu):
    """Test that to_dict() returns a deep copy and mutations don't affect the original."""
    p = Provenance.collect(cu, model="emt", params={"a": 1, "b": 2}, seed=0, device="cpu", dtype="float64")

    d1 = p.to_dict()
    d1["model"] = "TAMPERED_MODEL"
    d1["versions"]["ase"] = "TAMPERED_VERSION"

    d2 = p.to_dict()
    assert d2["model"] == "emt"
    assert d2["versions"]["ase"] != "TAMPERED_VERSION"


def test_rundir_collision_handling(cu, tmp_path):
    """Test that RunDir handles name collisions by adding numeric suffixes."""
    rd1 = RunDir.create("test", base=tmp_path / "runs")
    rd2 = RunDir.create("test", base=tmp_path / "runs")
    rd3 = RunDir.create("test", base=tmp_path / "runs")

    assert rd1.path != rd2.path
    assert rd2.path != rd3.path
    assert rd1.path != rd3.path
    assert rd1.path.is_dir()
    assert rd2.path.is_dir()
    assert rd3.path.is_dir()


def test_params_coercion_nested_dict_tuple_keys(cu):
    """Test that nested dicts with tuple keys are properly coerced and json.dumps-able."""
    params = {
        "pair_cutoffs": {(1, 2): 3.5, (1, 3): 4.0},
    }
    p = Provenance.collect(cu, model="emt", params=params, seed=0, device="cpu", dtype="float64")
    d = p.to_dict()

    # Tuple keys should become strings
    assert "(1, 2)" in d["params"]["pair_cutoffs"] or (1, 2) not in d["params"]["pair_cutoffs"]
    # Should be json.dumps-able
    import json
    json.dumps(d)  # Should not raise


def test_params_coercion_nested_dict_numpy_int_keys(cu):
    """Test that nested dicts with numpy int keys become real ints, not strings."""
    params = {
        "masses": {np.int64(29): 63.5, np.int64(8): 16.0},
    }
    p = Provenance.collect(cu, model="emt", params=params, seed=0, device="cpu", dtype="float64")
    d = p.to_dict()

    # Keys should be real ints, not strings
    assert 29 in d["params"]["masses"]
    assert 8 in d["params"]["masses"]
    assert isinstance(list(d["params"]["masses"].keys())[0], int)
    assert d["params"]["masses"][29] == 63.5
    assert d["params"]["masses"][8] == 16.0


def test_params_coercion_numpy_bool(cu):
    """Test that np.bool_ is properly coerced to JSON boolean, not string."""
    params = {
        "use_xc": np.bool_(True),
        "periodic": np.bool_(False),
    }
    p = Provenance.collect(cu, model="emt", params=params, seed=0, device="cpu", dtype="float64")
    d = p.to_dict()

    assert d["params"]["use_xc"] is True
    assert d["params"]["periodic"] is False
    assert isinstance(d["params"]["use_xc"], bool)
    assert isinstance(d["params"]["periodic"], bool)


def test_provenance_write_with_tuple_keys(cu, tmp_path):
    """Test that Provenance.write() succeeds with tuple-keyed params (regression check)."""
    params = {
        "pair_cutoffs": {(1, 2): 3.5, (1, 3): 4.0},
    }
    p = Provenance.collect(cu, model="emt", params=params, seed=0, device="cpu", dtype="float64")

    # This should not raise a TypeError about tuple keys
    prov_file = tmp_path / "provenance.json"
    p.write(prov_file)
    assert prov_file.exists()

    # Verify the file is valid JSON and readable
    import json
    with open(prov_file) as f:
        loaded = json.load(f)
    assert "pair_cutoffs" in loaded["params"]


def test_provenance_dtype_is_truthful_about_which_models_honor_it(cu):
    """L3: a CHGNet run recorded "dtype": "float64" although the factory
    drops the parameter entirely -- a provenance record stating something
    that was never true of the run it describes."""
    honored = Provenance.collect(cu, model="mace-mp", params={}, seed=0,
                                 device="cpu", dtype="float32").to_dict()
    assert honored["dtype_requested"] == "float32"
    assert honored["dtype"] == "float32"

    ignored = Provenance.collect(cu, model="chgnet", params={}, seed=0,
                                 device="cpu", dtype="float64").to_dict()
    assert ignored["dtype_requested"] == "float64"
    assert ignored["dtype"] != "float64"
    assert "not controlled" in ignored["dtype"]


def test_provenance_records_the_checkpoint_identifier(cu):
    """Spec section 6 requires it; mace-mp's was hardcoded inside the
    factory as model="medium" and never recorded."""
    d = Provenance.collect(cu, model="mace-mp", params={}, seed=0,
                           device="cpu", dtype="float64").to_dict()
    assert d["checkpoint"] == "medium"
    e = Provenance.collect(cu, model="emt", params={}, seed=0, device="cpu",
                           dtype="float64").to_dict()
    assert e["checkpoint"]
