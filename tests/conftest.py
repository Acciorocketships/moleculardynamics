import pytest
from ase.build import bulk


@pytest.fixture
def cu(tmp_path, monkeypatch):
    """Small Cu cell; cwd moved to tmp so runs/ lands in the sandbox.

    3x3x3 conventional-cell repeat -> 10.8 A cubic cell, 108 atoms. Sized to
    clear EMT's registered min-image requirement (2*5.0 cutoff + 0.5 margin
    = 10.5 A) so relax()'s min_image guard does not spuriously trip on this
    shared fixture; test_guards.py's own min-width test uses an explicit
    cutoff=10.0 (needing 20.5 A) specifically to still trip at this size.
    """
    monkeypatch.chdir(tmp_path)
    return bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))  # 108 atoms
