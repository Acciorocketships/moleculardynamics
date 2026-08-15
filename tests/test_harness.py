import json
import pytest
from xtal.guards import GuardConfig
from xtal.validation.references import REFERENCES, get_references, load_reference
from xtal.validation.harness import validate_structure, merge_scorecard, run_validation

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


# -- known defect: an uninstalled model used to abort the whole batch -------
#
# chgnet is a real entry in models.MODELS (so get_spec/model_version work
# fine on it -- they're pure registry lookups) but the chgnet package itself
# is not installed in this environment, only ase/numpy/spglib/pymatgen are.
# That means get_calculator("chgnet") -- reached from inside relax(), deep
# inside validate_structure() -- is the thing that actually raises
# ModuleNotFoundError, not the reference lookup or the registry lookup.
# Confirmed unavailable, not just "assumed": tests/conftest.py and this
# module never import chgnet either, so nothing else could be masking it.
def test_chgnet_is_not_installed_in_this_environment():
    import importlib.util
    assert importlib.util.find_spec("chgnet") is None


def test_validate_structure_records_unavailable_model_without_raising(tmp_path):
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure("chgnet", entry, md_steps=50,
                                out_dir=tmp_path / "scorecard")
    assert report["model"] == "chgnet"
    assert report["md_status"] == "unavailable"
    assert report["relax_converged"] is None
    assert report["relax_cell_err_pct"] is None
    assert report["md_cell_err_pct"] is None
    p = tmp_path / "scorecard" / "chgnet__cu_test.json"
    assert p.exists()
    assert json.loads(p.read_text())["md_status"] == "unavailable"


def test_run_validation_does_not_abort_on_leading_unavailable_model(tmp_path):
    """The exact defect: run_validation(["emt", "chgnet"]) used to raise
    ModuleNotFoundError and never even return, so nothing later in the
    --models list ran. Reproduced here with the uninstalled model listed
    FIRST (worst case: the old code died before touching the second entry
    at all) -- the fix must still reach and run emt afterward."""
    reports = run_validation(["chgnet", "emt"], tag="test",
                             out_dir=tmp_path / "scorecard", md_steps=50)
    assert len(reports) == 2
    by_model = {r["model"]: r for r in reports}
    assert by_model["chgnet"]["md_status"] == "unavailable"
    # emt actually ran (relax + md attempted), not skipped like chgnet --
    # whether it completed cleanly or a guard tripped along the way is
    # irrelevant to this defect; either outcome proves the batch continued.
    assert by_model["emt"]["md_status"] in ("completed", "failed")
    out_dir = tmp_path / "scorecard"
    assert (out_dir / "chgnet__cu_test.json").exists()
    assert (out_dir / "emt__cu_test.json").exists()


def test_merge_scorecard_renders_unavailable_row_without_crashing(tmp_path):
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure("chgnet", entry, md_steps=50,
                                out_dir=tmp_path / "scorecard")
    table = merge_scorecard([tmp_path / "scorecard" / "chgnet__cu_test.json"],
                            out_path=tmp_path / "scorecard.md")
    assert "chgnet" in table
    assert "unavailable" in table
    assert (tmp_path / "scorecard.md").exists()


def test_unavailable_row_not_confused_with_a_broken_install(tmp_path, monkeypatch):
    """The catch in validate_structure() is narrow (ModuleNotFoundError),
    not the broader ImportError -- a package that IS installed but broken
    (e.g. against an incompatible torch, raising a plain ImportError deep
    in its own import chain) is a real environment problem and must
    propagate, not get filed under the same routine "unavailable" status
    as "not installed here". This is the review round 1 correction: the
    original fix caught ImportError, which is too broad. A temporary
    registry entry (removed automatically by monkeypatch) keeps this from
    touching the real "chgnet" spec other tests rely on."""
    from xtal.models import MODELS, ModelSpec

    def _broken(device, dtype):
        raise ImportError("chgnet is installed but torch is incompatible")

    broken_spec = ModelSpec("chgnet_broken", 6.0, "none", "chgnet", _broken)
    monkeypatch.setitem(MODELS, "chgnet_broken", broken_spec)

    entry = next(e for e in REFERENCES if e.name == "cu_test")
    with pytest.raises(ImportError, match="incompatible"):
        validate_structure("chgnet_broken", entry, md_steps=50,
                           out_dir=tmp_path / "scorecard")


# -- known defect (review round 2): a missing reference CIF used to raise
# a raw FileNotFoundError out of validate_structure(), the same way an
# uninstalled model used to raise ModuleNotFoundError above. Every
# source="cod" entry (mgo, urea, cu_acac2 in the "smoke" set) has no
# curated CIF in this repo yet -- see xtal/validation/data/README.md --
# so this is not a contrived edge case, it's what running the README's own
# flagship `xtal validate --set smoke` example does today.
def test_run_validation_records_missing_reference_without_raising(tmp_path):
    reports = run_validation(["emt"], tag="smoke",
                             out_dir=tmp_path / "scorecard", md_steps=50)
    assert len(reports) == 3  # mgo, urea, cu_acac2 -- the smoke-tagged entries
    assert all(r["md_status"] == "missing_reference" for r in reports)
    assert all(r["model"] == "emt" for r in reports)
    assert {r["structure"] for r in reports} == {"mgo", "urea", "cu_acac2"}
    for r in reports:
        assert r["relax_converged"] is None
        assert r["relax_cell_err_pct"] is None
        assert (tmp_path / "scorecard" / f"emt__{r['structure']}.json").exists()


def test_missing_reference_and_unavailable_model_are_distinguishable(tmp_path):
    """A caller must be able to tell "go curate a CIF" apart from "go pip
    install a package" from the status string alone -- they are different
    problems with different fixes, so "missing_reference" must not collapse
    into "unavailable" (or vice versa)."""
    entry = next(e for e in REFERENCES if e.name == "mgo")  # cod, uncurated
    missing_ref = validate_structure("emt", entry, md_steps=50,
                                     out_dir=tmp_path / "scorecard")
    cu_test = next(e for e in REFERENCES if e.name == "cu_test")  # builtin
    unavailable = validate_structure("chgnet", cu_test, md_steps=50,
                                     out_dir=tmp_path / "scorecard")
    assert missing_ref["md_status"] == "missing_reference"
    assert unavailable["md_status"] == "unavailable"
    assert missing_ref["md_status"] != unavailable["md_status"]


def test_merge_scorecard_renders_missing_reference_row_without_crashing(tmp_path):
    entry = next(e for e in REFERENCES if e.name == "urea")
    validate_structure("emt", entry, md_steps=50, out_dir=tmp_path / "scorecard")
    table = merge_scorecard([tmp_path / "scorecard" / "emt__urea.json"],
                            out_path=tmp_path / "scorecard.md")
    assert "urea" in table
    assert "missing_reference" in table
    assert (tmp_path / "scorecard.md").exists()
