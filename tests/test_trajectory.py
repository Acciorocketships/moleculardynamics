import json
import pytest
import numpy as np
import ase.io
from ase.build import bulk
from xtal.results import RunDir, Trajectory, SCALAR_FIELDS, Provenance


def synth_run(tmp_path, n_warm=50, n_prod=200):
    rd = RunDir.create("synth", base=tmp_path / "runs")
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    Provenance.collect(atoms, model="emt", params={}, seed=1,
                       device="cpu", dtype="float64").write(rd.provenance_json)
    rows = []
    rng = np.random.default_rng(0)
    for i in range(n_warm + n_prod):
        stage = 0 if i < n_warm else 1
        a = 3.6 + (0.05 if stage == 0 else 0.0) + rng.normal(0, 1e-3)
        rows.append([i, i * 1.0, stage, -100 + rng.normal(0, .01), 1.0, 300.0,
                     a, a, a, 90, 90, 90, a ** 3, 0.0, 0.0])
    with open(rd.scalars_csv, "w") as fh:
        fh.write(",".join(SCALAR_FIELDS) + "\n")
        for r in rows:
            fh.write(",".join(f"{v:.8g}" for v in r) + "\n")
    with ase.io.Trajectory(rd.frames_traj, "w") as traj:
        for k in range(5):
            shifted = atoms.copy()
            shifted.positions[0, 0] += 4.0 * k   # deliberately outside the cell
            traj.write(shifted)
    rd.result_json.write_text(json.dumps({"status": "completed",
                                          "stopped_reason": None}))
    return rd, atoms


def test_scalars_and_frames(tmp_path):
    rd, atoms = synth_run(tmp_path)
    t = Trajectory(rd)
    assert t.ok and len(t.scalars) == 250 and t.n_frames == 5
    assert t.summary["status"] == "completed"
    assert t.provenance["model"] == "emt"


def test_warmup_excluded_from_averages(tmp_path):
    rd, _ = synth_run(tmp_path)
    t = Trajectory(rd)
    mean, err = t.lattice_parameters(equilibration=0.0)["a"]
    # warmup a=3.65 would pull the mean up; production-only stays at 3.6
    assert abs(mean - 3.6) < 0.005


def test_equilibration_fraction_applied(tmp_path):
    rd, _ = synth_run(tmp_path)
    t = Trajectory(rd)
    m0, _ = t.lattice_parameters(equilibration=0.0)["a"]
    m5, _ = t.lattice_parameters(equilibration=0.5)["a"]
    assert abs(m0 - 3.6) < 0.005 and abs(m5 - 3.6) < 0.005


def test_positions_not_wrapped(tmp_path):
    rd, atoms = synth_run(tmp_path)
    t = Trajectory(rd)
    last = t.last_atoms()
    assert last.positions[0, 0] > atoms.cell[0, 0]  # 16 Å > 3.6 Å: untouched


def test_export_extxyz(tmp_path):
    rd, _ = synth_run(tmp_path)
    t = Trajectory(rd)
    out = tmp_path / "out.extxyz"
    t.export(out)
    frames = ase.io.read(out, index=":")
    assert len(frames) == 5
    assert frames[-1].positions[0, 0] > 10  # still unwrapped after export


def test_density(tmp_path):
    rd, _ = synth_run(tmp_path)
    mean, err = Trajectory(rd).density()
    assert 8.5 < mean < 9.2  # Cu ~8.9 g/cm3


def test_last_atoms_on_empty_trajectory_is_readable(tmp_path):
    """A walltime stop before the first sampled frame used to give a bare
    IndexError from deep inside ase.io. Found by running slow MLIPs, where a
    walltime budget is a first-class feature rather than a corner case."""
    import ase.io as _aseio
    rd = RunDir.create("empty", base=tmp_path / "runs")
    with _aseio.Trajectory(rd.frames_traj, "w"):
        pass                                   # zero frames, valid file
    with pytest.raises(ValueError, match="contains no frames"):
        Trajectory(rd).last_atoms()
