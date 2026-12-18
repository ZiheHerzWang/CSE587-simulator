import subprocess
import sys

import pytest

import config


@pytest.mark.parametrize("module", ["acts", "audit", "probes", "relay_check", "report_a123", "run", "tokval"])
def test_relay_entry_point_imports_in_a_fresh_process(module):
    """The relay runs these as their own processes, where conftest.py has not put bigfive_pilot on sys.path."""
    r = subprocess.run([sys.executable, "-c", f"import {module}"], cwd=config.HERE, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
