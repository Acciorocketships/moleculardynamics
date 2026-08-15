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
