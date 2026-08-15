import json
import pytest
from xtal.guards import GuardConfig
from xtal.validation.references import REFERENCES, get_references, load_reference
from xtal.validation.harness import validate_structure, merge_scorecard

# Coordination guard miscalibration on close-packed metals (tracked
# separately; xtal/guards.py is untouched, no default changed): same
# precedent as tests/test_dynamics.py's _BULK_CU_GUARD, reused verbatim in
# tests/test_npt.py and tests/test_expansion.py. Bulk Cu's ordinary thermal
# vibration during MD nudges a second-shell metal-metal contact past the
# guard's bonded-neighbour cutoff and trips it; unrelated to the harness
# itself, so it is silenced here exactly like every other real-MD test on
# this fixture.
_BULK_CU_GUARD = GuardConfig(modes={"coordination": "off"})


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


def test_missing_cif_raises_actionable_error():
    """Every source="cod" entry is unfulfilled today (curation is out of
    scope for this task — see xtal/validation/data/README.md): load_reference
    must fail loudly and name the missing file, not silently fabricate or
    skip the structure."""
    entry = next(e for e in REFERENCES if e.name == "mgo")
    with pytest.raises(FileNotFoundError, match=r"mgo\.cif"):
        load_reference(entry)


def test_validate_structure_writes_json(cu, tmp_path):
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure(
        "emt", entry, md_steps=200, out_dir=tmp_path / "scorecard",
        md_kwargs=dict(warmup_steps=50, sample_interval=50, seed=1,
                       guard_config=_BULK_CU_GUARD))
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
