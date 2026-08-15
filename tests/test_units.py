import numpy as np
from xtal import units


def test_pressure_round_trip():
    assert units.to_gpa(units.to_ase_pressure(1.0)) == pytest_approx(1.0)


def test_one_gpa_in_ev_a3():
    # 1 GPa = 1/160.21766208 eV/Å³
    assert abs(units.to_ase_pressure(1.0) - 1.0 / 160.21766208) < 1e-9


def test_pressure_from_stress_sign():
    # ASE voigt stress, eV/Å³. Negative trace = compression = positive pressure.
    stress = np.array([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0]) * units.to_ase_pressure(1.0)
    assert abs(units.pressure_from_stress(stress) - 1.0) < 1e-9


def pytest_approx(x):
    import pytest
    return pytest.approx(x, rel=1e-9)
