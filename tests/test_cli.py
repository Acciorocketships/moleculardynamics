import json
import pytest
import ase.io
from ase import Atoms
from ase.build import bulk
from xtal.cli import main


# A registry entry whose package can never exist. The CLI validate tests used
# to key off chgnet being absent; installing chgnet (2026-08-26) made them run
# REAL chgnet MD instead of exercising the unavailable-model path, hanging the
# suite. Fifth instance in this project of a test encoding the absence of
# something as a fixture.
GHOST = "ghost-model-for-cli-tests"


@pytest.fixture
def ghost_model(monkeypatch):
    from xtal import models as _m
    monkeypatch.setitem(_m.MODELS, GHOST, _m.ModelSpec(
        name=GHOST, cutoff=5.0, dispersion="none",
        requires="a_module_that_will_never_exist_ghost",
        make=lambda device, dtype: __import__(
            "a_module_that_will_never_exist_ghost"),
        distribution="ghost-distribution"))
    return GHOST


def test_public_api_exports():
    import xtal
    for name in ("load", "relax", "md", "thermal_expansion",
                 "available_models", "GuardConfig", "Trajectory",
                 "make_supercell"):
        assert hasattr(xtal, name), name


def test_info(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "emt" in out


def test_info_lists_uninstalled_models_without_erroring(capsys, monkeypatch):
    """`xtal info` must enumerate every registered model and mark the
    uninstalled ones rather than raising.

    This used to assert "not installed" appears in the output, relying on no
    ML potential being present. It broke the moment mace/orb/mattersim/chgnet
    were installed (2026-08-26) -- the FOURTH test in this project to encode
    the absence of something as a fixture, after tests depending on NPT being
    unimplemented, on CIFs being uncurated, and on chgnet being absent. The
    registry entry is now synthetic, so the "not installed" branch is
    exercised whatever is actually installed.
    """
    from xtal import models as _m
    ghost = _m.ModelSpec(name="ghost-model", cutoff=5.0, dispersion="none",
                         requires="a_module_that_will_never_exist_qwerty",
                         make=lambda device, dtype: None,
                         distribution="ghost-distribution")
    monkeypatch.setitem(_m.MODELS, "ghost-model", ghost)
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "ghost-model" in out
    assert "not installed" in out          # the synthetic one, guaranteed
    assert "available" in out              # emt at minimum, always importable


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


def _write_undersized_cu(tmp_path):
    """32 atoms, 7.2 A cubic cell -- 2x2x2 conventional-cell repeat of
    fcc Cu (a=3.6). EMT's min-image requirement is 2*5.0 cutoff + 0.5
    margin = 10.5 A, so this clears no cutoff and needs a (2,2,2)
    supercell (256 atoms) to satisfy it -- the exact structure from the
    review's repro (`xtal md small.extxyz --model emt --ensemble NVT`
    silently building (2,2,2) and reporting a=14.4 A for a 7.2 A input)."""
    small = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    p = tmp_path / "small.extxyz"
    ase.io.write(str(p), small)
    return p


def test_cli_relax_refuses_undersized_cell_by_default(tmp_path, capsys, monkeypatch):
    """The CLI used to call structure.load(path, cutoff=...) with its
    default auto_supercell=True, silently building a supercell even though
    relax() itself refuses the exact same undersized cell with a clean
    RunFailure naming the min_image guard. The CLI must give the same
    refusal the Python API gives -- a readable non-zero exit, not a
    traceback and not a silent resize that changes the atom count/basis
    the reported energy and cell describe.
    """
    monkeypatch.chdir(tmp_path)
    p = _write_undersized_cu(tmp_path)
    code = main(["relax", str(p), "--model", "emt"])
    assert code == 1
    out = capsys.readouterr().out
    assert "min_image" in out
    assert "Traceback" not in out


def test_cli_md_refuses_undersized_cell_by_default(tmp_path, capsys, monkeypatch):
    """Same contract as test_cli_relax_refuses_undersized_cell_by_default,
    exercised through `xtal md` -- the command from the review's repro.
    Small --steps/--warmup-steps only to keep this test fast; the refusal
    must happen before any dynamics runs at all, so they should not matter
    to the outcome -- if the (unfixed) CLI actually ran the full 50_000
    step default on the silently-built 256-atom supercell instead of
    refusing, this test would time out rather than merely fail, which is
    itself part of what it is checking.
    """
    monkeypatch.chdir(tmp_path)
    p = _write_undersized_cu(tmp_path)
    code = main(["md", str(p), "--model", "emt", "--ensemble", "NVT",
                 "--steps", "20", "--warmup-steps", "0",
                 "--sample-interval", "10", "--seed", "1"])
    assert code == 1
    out = capsys.readouterr().out
    assert "min_image" in out
    assert "Traceback" not in out


def test_cli_relax_supercell_flag_builds_and_reports(tmp_path, capsys, monkeypatch):
    """The opt-in escape hatch: with --supercell, the CLI builds the same
    supercell load(..., auto_supercell=True) would, and (unlike a bare
    warnings.warn, which pytest/most shells will not surface inline) the
    output must actually say what was built and how many atoms resulted --
    32 atoms at 7.2 A becomes a (2,2,2) supercell, 256 atoms, before relax()
    ever runs.
    """
    monkeypatch.chdir(tmp_path)
    p = _write_undersized_cu(tmp_path)
    code = main(["relax", str(p), "--model", "emt", "--supercell"])
    assert code == 0
    out = capsys.readouterr().out
    assert "supercell" in out.lower()
    assert "(2, 2, 2)" in out
    assert "256" in out
    assert "converged" in out


def test_cli_md_supercell_flag_builds_and_reports(tmp_path, capsys, monkeypatch):
    """Same opt-in contract as the relax case, through `xtal md`."""
    monkeypatch.chdir(tmp_path)
    p = _write_undersized_cu(tmp_path)
    code = main(["md", str(p), "--model", "emt", "--ensemble", "NVT",
                 "--steps", "20", "--warmup-steps", "0",
                 "--sample-interval", "10", "--seed", "1", "--supercell"])
    assert code == 0
    out = capsys.readouterr().out
    assert "supercell" in out.lower()
    assert "(2, 2, 2)" in out
    assert "256" in out
    assert "completed" in out


def test_cli_supercell_flag_ignores_stale_info_when_no_resize_needed(
        cu, tmp_path, capsys):
    """A file can carry atoms.info["supercell_reps"] left over from some
    earlier, unrelated build (most realistically: it IS a prior run's own
    run_dir/input.extxyz, which stores whatever the atoms object carried
    at write time) without this load needing any resize at all --
    ensure_min_image only sets that key when IT builds a supercell, but
    ase.io.write/read round-trips arbitrary info keys regardless of who
    put them there or when. `cu` (108 atoms, 10.8 A cubic) already clears
    EMT's 10.5 A min-image requirement, so --supercell must do nothing --
    and must not report a supercell line just because a stale (2, 2, 2)
    key happens to be sitting in atoms.info.
    """
    cu.info["supercell_reps"] = (2, 2, 2)
    p = tmp_path / "cu_stale.extxyz"
    ase.io.write(str(p), cu)
    code = main(["relax", str(p), "--model", "emt", "--supercell"])
    assert code == 0
    out = capsys.readouterr().out
    assert "supercell built" not in out
    assert "converged" in out


def test_cli_supercell_flag_genuine_resize_reports_plain_ints(tmp_path, capsys, monkeypatch):
    """A real resize must still be reported correctly, with plain Python
    ints -- even when the input file ALSO carries a stale, round-trip-
    tainted supercell_reps in its info (e.g. left over from an unrelated
    earlier build). The old code trusted and composed that inherited
    value (`prior * reps`, both `np.int64` once read back from disk),
    so a genuine (2, 2, 2) resize on top of a stale (2, 2, 2) prior
    reported a fabricated `reps=(np.int64(4), np.int64(4), np.int64(4))`
    -- wrong magnitude AND numpy scalars. The report must instead reflect
    only what THIS call actually built, in plain ints.
    """
    monkeypatch.chdir(tmp_path)
    small = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))  # 32 atoms, 7.2 A
    small.info["supercell_reps"] = (2, 2, 2)  # stale, unrelated to this load
    p = tmp_path / "small_stale.extxyz"
    ase.io.write(str(p), small)  # round-trips supercell_reps to np.int64 on read
    code = main(["relax", str(p), "--model", "emt", "--supercell"])
    assert code == 0
    out = capsys.readouterr().out
    assert "supercell built: reps=(2, 2, 2) -> 256 atoms (was 32)" in out
    assert "np.int64" not in out


def test_cli_md_supercell_round_trip_reports_no_supercell_on_second_run(
        tmp_path, capsys, monkeypatch):
    """The review's own repro: `md --supercell` on an undersized cell
    writes its resolved (already-expanded) atoms to run_dir/input.extxyz,
    supercell_reps and all. Feeding THAT file back through `md --supercell`
    needs no further resize (256 atoms at 14.4 A clears EMT's 10.5 A
    requirement) and must report no supercell line on the second run --
    not a fabricated "supercell built" fed by the stale key the first run's
    own output happens to carry.
    """
    monkeypatch.chdir(tmp_path)
    p = _write_undersized_cu(tmp_path)
    code = main(["md", str(p), "--model", "emt", "--ensemble", "NVT",
                 "--steps", "10", "--warmup-steps", "0",
                 "--sample-interval", "5", "--seed", "1", "--supercell"])
    assert code == 0
    out = capsys.readouterr().out
    assert "supercell built" in out
    run_dir_line = [l for l in out.splitlines() if l.startswith("completed:")][0]
    run_dir = run_dir_line.split("completed:", 1)[1].strip()
    capsys.readouterr()

    code2 = main(["md", f"{run_dir}/input.extxyz", "--model", "emt",
                  "--ensemble", "NVT", "--steps", "10", "--warmup-steps", "0",
                  "--sample-interval", "5", "--seed", "1", "--supercell"])
    assert code2 == 0
    out2 = capsys.readouterr().out
    assert "supercell built" not in out2
    assert "completed" in out2


def test_cli_scorecard(tmp_path, capsys):
    j = tmp_path / "emt__x.json"
    j.write_text(json.dumps({"model": "emt", "structure": "x",
                             "relax_converged": True, "relax_cell_err_pct": 1.0,
                             "md_status": "completed", "md_cell_err_pct": 2.0,
                             "guard": None}))
    assert main(["scorecard", str(j)]) == 0
    assert "emt" in capsys.readouterr().out


def test_cli_validate_continues_past_uninstalled_model(tmp_path, capsys, monkeypatch, ghost_model):
    """End-to-end: `xtal validate --models emt,chgnet` must not abort just
    because chgnet isn't installed in this environment -- it should run
    what it can (emt) and record chgnet as unavailable, exiting 0 because
    SOMETHING ran."""
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "scorecard"
    code = main(["validate", "--models", f"emt,{ghost_model}", "--set", "test",
                 "--out", str(out_dir), "--md-steps", "50"])
    assert code == 0
    jsons = sorted(out_dir.glob("*.json"))
    names = {p.name for p in jsons}
    assert "emt__cu_test.json" in names
    assert f"{ghost_model}__cu_test.json" in names
    chgnet_report = json.loads((out_dir / f"{ghost_model}__cu_test.json").read_text())
    assert chgnet_report["md_status"] == "unavailable"
    out = capsys.readouterr().out
    assert "emt" in out and ghost_model in out


def test_cli_validate_all_unavailable_exits_nonzero(tmp_path, monkeypatch, ghost_model):
    """If every requested model is uninstalled, nothing could be run at
    all -- that's the one case `xtal validate` should fail loudly on."""
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "scorecard"
    code = main(["validate", "--models", ghost_model, "--set", "test",
                 "--out", str(out_dir), "--md-steps", "50"])
    assert code != 0


def test_cli_validate_smoke_set_reports_missing_reference_cleanly(tmp_path, capsys, monkeypatch):
    from xtal.validation import references as _refs
    monkeypatch.setattr(_refs, "_DATA", tmp_path / "empty_refs")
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
