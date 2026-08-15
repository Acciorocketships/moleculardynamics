import json
import ase.io
from ase import Atoms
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


def test_info_lists_uninstalled_models_without_erroring(capsys):
    """No ML potential packages are installed in this environment (only
    ase/numpy/spglib/pymatgen) -- `xtal info` must still enumerate every
    registered model and mark the uninstalled ones, not raise."""
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "not installed" in out
    # emt is the only model importable in this environment.
    assert "available" in out


def test_cli_relax(cu, tmp_path, capsys):
    p = tmp_path / "cu.extxyz"
    ase.io.write(str(p), cu)
    assert main(["relax", str(p), "--model", "emt"]) == 0
    out = capsys.readouterr().out
    assert "converged" in out and "energy" in out


def test_cli_relax_reports_guard_trip_cleanly(tmp_path, capsys, monkeypatch):
    """Guard trips come back from relax()/md() as RunFailure, never a raised
    exception -- the CLI's job is to turn that into a clean non-zero exit
    with a readable message, not let a traceback through. Two Cu atoms
    0.3 A apart (in a cell otherwise large enough to clear EMT's min-image
    requirement) reliably trips the close_contact guard at step 0, with no
    ML potential needed."""
    monkeypatch.chdir(tmp_path)
    a = 11.0
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0.3, 0, 0]],
                  cell=[a, a, a], pbc=True)
    p = tmp_path / "overlap.extxyz"
    ase.io.write(str(p), atoms)
    code = main(["relax", str(p), "--model", "emt"])
    assert code == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and "close_contact" in out
    assert "Traceback" not in out


def test_cli_md(cu, tmp_path, capsys):
    p = tmp_path / "cu.extxyz"
    ase.io.write(str(p), cu)
    code = main(["md", str(p), "--model", "emt", "--ensemble", "NVT",
                 "--T", "300", "--steps", "200", "--warmup-steps", "50",
                 "--sample-interval", "50", "--seed", "1"])
    assert code == 0
    assert "runs" in capsys.readouterr().out


def test_cli_md_reports_guard_trip_cleanly(tmp_path, capsys, monkeypatch):
    """Same guard-trip contract as relax (see
    test_cli_relax_reports_guard_trip_cleanly), exercised through md: a
    guard trip must come back as a clean non-zero exit with a readable
    message, never a traceback. The same overlapping-atoms structure (two
    Cu atoms 0.3 A apart) blows up EMT's energy within the first couple of
    steps once dynamics starts, tripping the energy guard -- no ML
    potential needed."""
    monkeypatch.chdir(tmp_path)
    a = 11.0
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0.3, 0, 0]],
                  cell=[a, a, a], pbc=True)
    p = tmp_path / "overlap.extxyz"
    ase.io.write(str(p), atoms)
    code = main(["md", str(p), "--model", "emt", "--ensemble", "NVT",
                 "--steps", "200", "--warmup-steps", "0",
                 "--sample-interval", "20", "--seed", "1"])
    assert code == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and "guard=" in out
    assert "Traceback" not in out


def test_cli_scorecard(tmp_path, capsys):
    j = tmp_path / "emt__x.json"
    j.write_text(json.dumps({"model": "emt", "structure": "x",
                             "relax_converged": True, "relax_cell_err_pct": 1.0,
                             "md_status": "completed", "md_cell_err_pct": 2.0,
                             "guard": None}))
    assert main(["scorecard", str(j)]) == 0
    assert "emt" in capsys.readouterr().out


def test_cli_validate_continues_past_uninstalled_model(tmp_path, capsys, monkeypatch):
    """End-to-end: `xtal validate --models emt,chgnet` must not abort just
    because chgnet isn't installed in this environment -- it should run
    what it can (emt) and record chgnet as unavailable, exiting 0 because
    SOMETHING ran."""
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "scorecard"
    code = main(["validate", "--models", "emt,chgnet", "--set", "test",
                 "--out", str(out_dir), "--md-steps", "50"])
    assert code == 0
    jsons = sorted(out_dir.glob("*.json"))
    names = {p.name for p in jsons}
    assert "emt__cu_test.json" in names
    assert "chgnet__cu_test.json" in names
    chgnet_report = json.loads((out_dir / "chgnet__cu_test.json").read_text())
    assert chgnet_report["md_status"] == "unavailable"
    out = capsys.readouterr().out
    assert "emt" in out and "chgnet" in out


def test_cli_validate_all_unavailable_exits_nonzero(tmp_path, monkeypatch):
    """If every requested model is uninstalled, nothing could be run at
    all -- that's the one case `xtal validate` should fail loudly on."""
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "scorecard"
    code = main(["validate", "--models", "chgnet", "--set", "test",
                 "--out", str(out_dir), "--md-steps", "50"])
    assert code != 0


def test_cli_validate_smoke_set_reports_missing_reference_cleanly(tmp_path, capsys, monkeypatch):
    """This is the README's own flagship example (`xtal validate --set
    smoke`) -- none of the smoke set's reference CIFs are curated into
    this repo yet (see xtal/validation/data/README.md), so every row comes
    back "missing_reference" and nothing at all could be run. That must
    still be a clean, readable non-zero exit -- not a raw FileNotFoundError
    traceback, even though emt itself is installed and would otherwise
    work fine."""
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "scorecard"
    code = main(["validate", "--models", "emt", "--set", "smoke",
                 "--out", str(out_dir), "--md-steps", "50"])
    assert code != 0
    out = capsys.readouterr().out
    assert "missing_reference" in out
    assert "Traceback" not in out
    jsons = sorted(out_dir.glob("*.json"))
    assert len(jsons) == 3  # mgo, urea, cu_acac2
    for p in jsons:
        assert json.loads(p.read_text())["md_status"] == "missing_reference"
