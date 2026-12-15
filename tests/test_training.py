"""Runs the real programs under a local mpirun: env/bin/python -m pytest tests"""
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def run_train(tmp_path, workers, epochs=1, lr=1.0, mode="torch", extra=()):
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
  env = {**os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "OMP_NUM_THREADS": "1"}
  return subprocess.run(
    ["mpirun", "--oversubscribe", "-np", str(workers), sys.executable, str(ROOT / "train.py"),
     "--mode", mode, "--epochs", str(epochs), "--lr", str(lr),
     "--train-prefix", str(tmp_path / "train"), "--model-output", str(tmp_path / "model.npz"), *extra],
    env=env, capture_output=True, text=True, timeout=60)


def write_shards(tmp_path, X, y, workers):
  for rank, (Xr, yr) in enumerate(zip(np.split(X, workers), np.split(y, workers))):
    np.savez(tmp_path / f"train_{rank}.npz", X=Xr, y=yr)


def load_model(tmp_path):
  with np.load(tmp_path / "model.npz") as m:
    return m["w"], m["b"]


def reference(X, y, epochs, lr):
  """Independent float64 implementation using the closed-form gradient."""
  X = X.astype(np.float64)
  w, b = np.zeros(X.shape[1]), 0.0
  for _ in range(epochs):
    error = 1 / (1 + np.exp(-(X @ w + b))) - y
    w, b = w - lr * X.T @ error / len(y), b - lr * error.mean()
  return w, b


def test_assignment_example(tmp_path):
  X = np.array([[2, 0], [0, 2], [1, 1], [-1, 1]], dtype=np.float32)
  write_shards(tmp_path, X, np.array([1, 0, 1, 0]), workers=2)
  np.savez(tmp_path / "test.npz", X=X)

  result = run_train(tmp_path, workers=2)
  assert result.returncode == 0, result.stderr
  w, b = load_model(tmp_path)
  assert w.tolist() == [0.5, -0.25] and w.dtype == np.float32
  assert b == 0 and b.shape == ()

  subprocess.run(
    [sys.executable, str(ROOT / "infer.py"), "--model-input", str(tmp_path / "model.npz"),
     "--test-file", str(tmp_path / "test.npz"), "--output", str(tmp_path / "predictions.npy")], check=True)
  assert np.load(tmp_path / "predictions.npy").tolist() == [1, 0, 1, 0]


@pytest.mark.parametrize("workers", [1, 3, 4])
def test_same_model_for_any_number_of_workers(tmp_path, workers):
  rng = np.random.default_rng(0)
  X = rng.standard_normal((240, 7), dtype=np.float32)
  y = (X @ rng.standard_normal(7) + 0.5 > 0).astype(np.int64)
  write_shards(tmp_path, X, y, workers)

  result = run_train(tmp_path, workers, epochs=50, lr=0.5)
  assert result.returncode == 0, result.stderr
  w, b = load_model(tmp_path)
  w_ref, b_ref = reference(X, y, epochs=50, lr=0.5)
  np.testing.assert_allclose(w, w_ref, atol=1e-5)
  np.testing.assert_allclose(b, b_ref, atol=1e-5)


def test_confident_mistakes_still_give_a_gradient(tmp_path):
  # After epoch 1 the second sample has score 22.5 but label 0. A separate float32
  # sigmoid rounds to 1 there and its gradient vanishes.
  np.savez(tmp_path / "train_0.npz", X=np.array([[10], [1]], dtype=np.float32), y=np.array([1, 0]))
  result = run_train(tmp_path, workers=1, epochs=2, lr=10)
  assert result.returncode == 0, result.stderr
  w, b = load_model(tmp_path)
  np.testing.assert_allclose([w[0], b], [17.5, -5], atol=1e-4)


def test_metrics_file(tmp_path):
  write_shards(tmp_path, np.ones((4, 3), dtype=np.float32), np.array([1, 0, 1, 0]), workers=2)
  result = run_train(tmp_path, workers=2, epochs=5, extra=["--metrics-output", str(tmp_path / "metrics.json")])
  assert result.returncode == 0, result.stderr
  metrics = json.loads((tmp_path / "metrics.json").read_text())
  assert (metrics["mode"], metrics["workers"], metrics["features"]) == ("torch", 2, 3)
  assert [w["rank"] for w in metrics["per_worker"]] == [0, 1]
  for worker in metrics["per_worker"]:
    assert all(len(worker[k]) == 5 for k in ("compute_s", "communication_s", "local_loss"))


def test_one_failing_worker_stops_the_run(tmp_path):
  np.savez(tmp_path / "train_0.npz", X=np.ones((2, 3), dtype=np.float32), y=np.array([0, 1]))
  result = run_train(tmp_path, workers=2)  # train_1.npz is missing
  assert result.returncode != 0
  assert "train_1.npz" in result.stderr


def test_optimized_mode_is_rejected_for_now(tmp_path):
  result = run_train(tmp_path, workers=2, mode="optimized")
  assert result.returncode != 0
  assert "not implemented" in result.stderr
