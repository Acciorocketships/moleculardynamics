import pytest
from ase.build import bulk


@pytest.fixture
def cu(tmp_path, monkeypatch):
    """Small Cu cell; cwd moved to tmp so runs/ lands in the sandbox."""
    monkeypatch.chdir(tmp_path)
    return bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))  # 32 atoms
