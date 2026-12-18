"""Optimized averaging is correct, and bitwise identical on all workers, for every kind of plan."""
import json
import os
import subprocess
import sys

import pytest

from test_planning import CENTRAL_A, EQUAL, network
from test_training import ROOT, free_port


def run(workers, latency=None, transfer=None, plan=None):
  env = {**os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": free_port(), "OMP_NUM_THREADS": "1",
         "PYTHONPATH": str(ROOT)}
  result = subprocess.run(
    ["mpirun", "--oversubscribe", "-np", str(workers), sys.executable, str(ROOT / "tests/check_average.py"),
     json.dumps([latency, transfer, plan])], env=env, capture_output=True, text=True, timeout=90)
  assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("workers", [1, 2, 5, 8])
def test_with_real_measurements(workers):
  run(workers)


@pytest.mark.parametrize("layout, distances, transfer, plan", [
  ("AAAABBBB", EQUAL, 16, "leaders swap"),
  ("ABCABAAA", EQUAL, 16, "leaders swap"),
  ("AABBCCDD", CENTRAL_A, 0.01, "tree"),
  ("A" * 8, {}, 17, "tree"),
])
def test_with_made_up_measurements(layout, distances, transfer, plan):
  run(len(layout), *network(layout, distances, transfer=transfer), plan)
