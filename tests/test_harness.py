import json
from pathlib import Path
import pytest
from xtal.validation.references import REFERENCES, get_references, load_reference
from xtal.validation.harness import validate_structure, merge_scorecard, run_validation



@pytest.fixture(autouse=True)
def _runs_in_tmp(tmp_path, monkeypatch):
    """Keep run directories out of the repo.

    validate_structure() -> md() creates runs/<name>-<timestamp>/ relative to
    the working directory. These tests passed tmp_path for `out_dir` (the
    scorecard) but never chdir'd, so every MD run left a directory in the repo
    root -- 156 of them by 2026-08-27. Gitignored, so harmless, but noise that
    grows every run.
    """
    monkeypatch.chdir(tmp_path)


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


@pytest.fixture
def no_cifs(tmp_path, monkeypatch):
    """Point the reference data directory at an empty dir.

    These tests exercise the missing-reference PATH, not the fact that any
    particular structure is uncurated. Pinning them to specific names (mgo,
    urea, ...) made them fail the moment those CIFs were curated -- the same
    class of breakage as a test that depends on a feature being
    unimplemented. Redirecting the data dir keeps them testing the mechanism
    forever, whatever the curation state.
    """
    from xtal.validation import references as _refs
    monkeypatch.setattr(_refs, "_DATA", tmp_path / "empty_refs")
    return tmp_path


def test_missing_cif_raises_actionable_error(no_cifs):
    """load_reference must fail loudly and name the missing file, not
    silently fabricate or skip the structure."""
    entry = next(e for e in REFERENCES if e.name == "mgo")
    with pytest.raises(FileNotFoundError, match=r"mgo\.cif"):
        load_reference(entry)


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


# -- known defect: an uninstalled model used to abort the whole batch -------
#
# These tests used to key off chgnet being absent from the environment, and
# broke the moment chgnet was installed (2026-08-26) -- the third time a test
# in this project encoded the ABSENCE of something as a fixture, after tests
# that depended on NPT being unimplemented and on reference CIFs being
# uncurated. Each time the test passed for the right reason until the world
# changed underneath it, then silently started testing something else.
#
# Now the unavailable model is synthetic: a registry entry whose `requires`
# names a module that cannot exist, so the ModuleNotFoundError is guaranteed
# and comes from the same place a real missing package would raise it --
# inside get_calculator(), reached from relax(), deep inside
# validate_structure().
UNINSTALLABLE = "test-model-that-cannot-exist"


@pytest.fixture
def uninstalled_model(monkeypatch):
    from xtal import models as _m
    spec = _m.ModelSpec(
        name=UNINSTALLABLE, cutoff=5.0, dispersion="none",
        requires="a_module_that_will_never_be_installed_xyzzy",
        make=lambda device, dtype: __import__(
            "a_module_that_will_never_be_installed_xyzzy"),
        distribution="a-distribution-that-does-not-exist",
    )
    monkeypatch.setitem(_m.MODELS, UNINSTALLABLE, spec)
    return UNINSTALLABLE


def test_the_synthetic_uninstalled_model_really_is_unimportable(uninstalled_model):
    import importlib.util
    from xtal.models import get_spec
    assert importlib.util.find_spec(get_spec(uninstalled_model).requires) is None


def test_validate_structure_records_unavailable_model_without_raising(tmp_path, uninstalled_model):
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure(uninstalled_model, entry, md_steps=50,
                                out_dir=tmp_path / "scorecard")
    assert report["model"] == uninstalled_model
    assert report["md_status"] == "unavailable"
    assert report["relax_converged"] is None
    assert report["relax_cell_err_pct"] is None
    assert report["md_cell_err_pct"] is None
    p = tmp_path / "scorecard" / f"{uninstalled_model}__cu_test.json"
    assert p.exists()
    assert json.loads(p.read_text())["md_status"] == "unavailable"


def test_run_validation_does_not_abort_on_leading_unavailable_model(tmp_path, uninstalled_model):
    """The exact defect: run_validation(["emt", "chgnet"]) used to raise
    ModuleNotFoundError and never even return, so nothing later in the
    --models list ran. Reproduced here with the uninstalled model listed
    FIRST (worst case: the old code died before touching the second entry
    at all) -- the fix must still reach and run emt afterward."""
    reports = run_validation([uninstalled_model, "emt"], tag="test",
                             out_dir=tmp_path / "scorecard", md_steps=50)
    assert len(reports) == 2
    by_model = {r["model"]: r for r in reports}
    assert by_model[uninstalled_model]["md_status"] == "unavailable"
    # emt actually ran (relax + md attempted), not skipped like chgnet --
    # whether it completed cleanly or a guard tripped along the way is
    # irrelevant to this defect; either outcome proves the batch continued.
    assert by_model["emt"]["md_status"] in ("completed", "failed")
    out_dir = tmp_path / "scorecard"
    assert (out_dir / f"{uninstalled_model}__cu_test.json").exists()
    assert (out_dir / "emt__cu_test.json").exists()


def test_merge_scorecard_renders_unavailable_row_without_crashing(tmp_path, uninstalled_model):
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure(uninstalled_model, entry, md_steps=50,
                                out_dir=tmp_path / "scorecard")
    table = merge_scorecard([tmp_path / "scorecard" / f"{uninstalled_model}__cu_test.json"],
                            out_path=tmp_path / "scorecard.md")
    assert uninstalled_model in table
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
# uninstalled model used to raise ModuleNotFoundError above. Some
# source="cod" entries are still uncurated (quartz, naphthalene, calcite,
# mof5), so this is not a contrived edge case -- it is what `xtal validate
# --set full` does today. The no_cifs fixture makes the test independent of
# exactly which ones are curated.
def test_run_validation_records_missing_reference_without_raising(tmp_path, no_cifs):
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


def test_missing_reference_and_unavailable_model_are_distinguishable(tmp_path, no_cifs, uninstalled_model):
    """A caller must be able to tell "go curate a CIF" apart from "go pip
    install a package" from the status string alone -- they are different
    problems with different fixes, so "missing_reference" must not collapse
    into "unavailable" (or vice versa)."""
    entry = next(e for e in REFERENCES if e.name == "mgo")  # cod, uncurated
    missing_ref = validate_structure("emt", entry, md_steps=50,
                                     out_dir=tmp_path / "scorecard")
    cu_test = next(e for e in REFERENCES if e.name == "cu_test")  # builtin
    unavailable = validate_structure(uninstalled_model, cu_test, md_steps=50,
                                     out_dir=tmp_path / "scorecard")
    assert missing_ref["md_status"] == "missing_reference"
    assert unavailable["md_status"] == "unavailable"
    assert missing_ref["md_status"] != unavailable["md_status"]


def test_merge_scorecard_renders_missing_reference_row_without_crashing(tmp_path, no_cifs):
    entry = next(e for e in REFERENCES if e.name == "urea")
    validate_structure("emt", entry, md_steps=50, out_dir=tmp_path / "scorecard")
    table = merge_scorecard([tmp_path / "scorecard" / "emt__urea.json"],
                            out_path=tmp_path / "scorecard.md")
    assert "urea" in table
    assert "missing_reference" in table
    assert (tmp_path / "scorecard.md").exists()


# -- CRITICAL 2: the comparison must be supercell-aware ---------------------
#
# validate_structure() loads the reference with the model's cutoff, which
# auto-supercells undersized cells, and then compared the resulting a,b,c
# directly against entry.expected_cellpar -- the deposited SINGLE-cell
# value. Every COD entry would have reported ~200% error (mgo loads as a
# 3x3x3 supercell, 12.636 A, against a deposited 4.212 A). The tell was
# inside references.py itself: cu_test's reference was hand-scaled by 3 to
# match its own 3x3x3 builtin while every COD entry carried the unscaled
# deposited value -- two conventions in one table, invisible only because
# cu_test was the sole executable entry.
def test_cell_err_pct_known_values():
    """The unit test whose absence let this ship: a hand-computed
    (cellpar, reference) pair with the answer written out."""
    from xtal.validation.harness import _cell_err_pct
    # 2% long on a, 1% short on b, exact on c -> max |err| = 2%.
    cellpar = (4.08, 3.96, 5.00, 90.0, 90.0, 90.0)
    reference = (4.00, 4.00, 5.00, 90.0, 90.0, 90.0)
    assert _cell_err_pct(cellpar, reference) == pytest.approx(2.0)
    # exact match -> 0
    assert _cell_err_pct(reference, reference) == pytest.approx(0.0)
    # a 3x3x3 supercell of an exact match is an exact match, not 200% error
    super_cp = (12.0, 12.0, 15.0, 90.0, 90.0, 90.0)
    assert _cell_err_pct(super_cp, reference) == pytest.approx(200.0)
    assert _cell_err_pct(super_cp, reference, reps=(3, 3, 3)) == pytest.approx(0.0)
    # anisotropic reps are divided per axis
    assert _cell_err_pct((8.0, 4.0, 5.0, 90, 90, 90), reference,
                         reps=(2, 1, 1)) == pytest.approx(0.0)


def test_angle_err_deg_known_values():
    """_cell_err_pct sliced cp[:3] and ignored angles entirely, so a model
    that keeps a,b,c while distorting the angles scored as passing.
    Reported in absolute degrees: a percentage on an angle near 90 is
    meaningless, and supercelling never changes an angle."""
    from xtal.validation.harness import _angle_err_deg
    reference = (4.0, 4.0, 5.0, 90.0, 90.0, 120.0)
    assert _angle_err_deg((4.0, 4.0, 5.0, 90.0, 90.0, 120.0),
                          reference) == pytest.approx(0.0)
    assert _angle_err_deg((4.0, 4.0, 5.0, 92.5, 90.0, 118.0),
                          reference) == pytest.approx(2.5)


def test_load_reference_records_supercell_reps_applied():
    """The harness can only correct for the supercell if loading reports
    what it applied."""
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    single = load_reference(entry)
    assert single.info.get("supercell_reps", (1, 1, 1)) == (1, 1, 1)
    assert len(single) == 4                      # the deposited conventional cell
    expanded = load_reference(entry, cutoff=5.0)  # EMT: needs 10.5 A
    assert expanded.info["supercell_reps"] == (3, 3, 3)
    assert len(expanded) == 4 * 27


def test_reference_cellpars_are_all_single_cell_values():
    """One convention for the whole table: every expected_cellpar is the
    DEPOSITED single cell. cu_test used to carry (3.615*3,)*3 to match its
    own builtin's 3x3x3 repeat."""
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    assert entry.expected_cellpar[:3] == pytest.approx((3.615,) * 3)


def test_supercelled_load_compares_correctly_against_single_cell_reference(tmp_path):
    """End to end: emt + cu_test loads as a 3x3x3 supercell (10.845 A)
    against a deposited 3.615 A reference. Before the fix this reported
    200% error for every COD entry."""
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure(
        "emt", entry, md_steps=200, out_dir=tmp_path / "scorecard",
        md_kwargs=dict(warmup_steps=50, sample_interval=50))
    assert report["relax_cell_err_pct"] < 5.0, report["relax_cell_err_pct"]
    assert report["relax_angle_err_deg"] < 1.0
    assert report["supercell_reps"] == [3, 3, 3]


def test_report_carries_explicit_pass_fail_against_its_own_tolerance(tmp_path):
    """ReferenceEntry.tolerance_pct was never consumed anywhere in the
    harness, so spec section 15's "within 3%" was never actually evaluated
    by the tool that exists to evaluate it."""
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure(
        "emt", entry, md_steps=200, out_dir=tmp_path / "scorecard",
        md_kwargs=dict(warmup_steps=50, sample_interval=50))
    assert report["tolerance_pct"] == entry.tolerance_pct
    assert report["tolerance_deg"] == entry.tolerance_deg
    assert report["relax_within_tolerance"] is True
    assert report["md_within_tolerance"] in (True, False)
    table = merge_scorecard([tmp_path / "scorecard" / "emt__cu_test.json"])
    assert "PASS" in table or "FAIL" in table


def test_tolerance_verdict_is_false_when_the_error_exceeds_tolerance():
    from xtal.validation.harness import _within
    assert _within(2.9, 3.0) is True
    assert _within(3.1, 3.0) is False
    assert _within(None, 3.0) is None


# -- L2: validation runs must be seeded and traceable ----------------------
def test_validation_md_is_seeded_and_reproducible(tmp_path):
    """harness.md() was called with no seed, so it drew from OS entropy:
    the headline md_cell_err_pct moved 42% between identical invocations
    (0.4599 vs 0.3248) and produced one observed flaky test."""
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    kwargs = dict(md_steps=200, md_kwargs=dict(warmup_steps=50, sample_interval=50))
    a = validate_structure("emt", entry, out_dir=tmp_path / "a", **kwargs)
    b = validate_structure("emt", entry, out_dir=tmp_path / "b", **kwargs)
    assert a["md_cell_err_pct"] == b["md_cell_err_pct"]
    assert a["seed"] == b["seed"]


def test_scorecard_records_seed_and_run_dir(tmp_path):
    """Nothing tied a scorecard row to the provenance record that DOES
    carry the seed. thermal_expansion already does this correctly via
    ExpansionResult.run_dirs."""
    import json as _json
    from pathlib import Path as _Path
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure(
        "emt", entry, md_steps=200, out_dir=tmp_path / "scorecard",
        md_kwargs=dict(warmup_steps=50, sample_interval=50))
    on_disk = _json.loads(
        (tmp_path / "scorecard" / "emt__cu_test.json").read_text())
    assert on_disk["seed"] is not None
    assert on_disk["run_dir"]
    prov = _json.loads((_Path(on_disk["run_dir"]) / "provenance.json").read_text())
    assert prov["seed"] == on_disk["seed"]


def test_explicit_seed_overrides_the_default(tmp_path):
    entry = next(e for e in REFERENCES if e.name == "cu_test")
    report = validate_structure(
        "emt", entry, md_steps=200, seed=4242, out_dir=tmp_path / "scorecard",
        md_kwargs=dict(warmup_steps=50, sample_interval=50))
    assert report["seed"] == 4242


# -- found by running the real pipeline, not by review: validate_structure()
# accepted md_kwargs but run_validation() did not forward it, and neither
# accepted relax_kwargs at all. So the batch entry point behind
# `xtal validate` could not configure precision, guards, warmup or sampling
# on EITHER leg. Invisible to a reviewer reading the signature (it looks
# complete on its own); immediate the first time you try to pass something
# through it.
def test_run_validation_forwards_md_kwargs(tmp_path):
    reports = run_validation(["emt"], tag="test", out_dir=tmp_path / "sc",
                             md_steps=20,
                             md_kwargs=dict(warmup_steps=5, sample_interval=5))
    assert reports[0]["md_status"] == "completed"
    prov = json.loads((Path(reports[0]["run_dir"]) / "provenance.json").read_text())
    assert prov["params"]["warmup_steps"] == 5
    assert prov["params"]["sample_interval"] == 5


def test_run_validation_forwards_relax_kwargs(tmp_path):
    """The relax leg is a different computation from the MD leg, with its own
    precision needs and its own cost. A caller must be able to configure it."""
    loose = run_validation(["emt"], tag="test", out_dir=tmp_path / "loose",
                           md_steps=20,
                           relax_kwargs=dict(fmax=0.3, steps=5),
                           md_kwargs=dict(warmup_steps=5, sample_interval=5))[0]
    tight = run_validation(["emt"], tag="test", out_dir=tmp_path / "tight",
                           md_steps=20,
                           relax_kwargs=dict(fmax=0.001, steps=3),
                           md_kwargs=dict(warmup_steps=5, sample_interval=5))[0]
    # A 3-step budget against fmax=0.001 cannot converge; a 5-step budget
    # against fmax=0.3 can. If relax_kwargs were ignored, both legs would run
    # with identical defaults and these two flags could not differ.
    assert loose["relax_converged"] is True
    assert tight["relax_converged"] is False
