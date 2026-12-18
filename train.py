import argparse
import json
import socket
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from comm import MODES, Communicator
from model import LogRegression


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--mode", choices=MODES, required=True)
  parser.add_argument("--epochs", type=int, required=True)
  parser.add_argument("--lr", type=float, required=True)
  parser.add_argument("--train-prefix", required=True, help="worker r reads <prefix>_<r>.npz")
  parser.add_argument("--model-output", required=True)
  parser.add_argument("--metrics-output", help="optional JSON file with timings of every worker")
  return parser.parse_args()


def load_data(path):
  with np.load(path) as data:
    X = torch.from_numpy(data["X"].astype(np.float32, copy=False))
    y = torch.from_numpy(data["y"].astype(np.float32))
  return X, y


def train(model, X, y, epochs, lr, comm):
  """Full-batch gradient descent. Returns per-epoch times and local losses."""
  metrics = {"compute_s": [], "communication_s": [], "local_loss": []}

  for _ in range(epochs):
    epoch_start = time.perf_counter()

    model.zero_grad()
    loss = nn.functional.binary_cross_entropy_with_logits(model(X), y)
    loss.backward()
    grad = parameters_to_vector([model.w.grad, model.b.grad])

    # Includes waiting for slower workers.
    comm_start = time.perf_counter()
    comm.average_(grad)
    comm_time = time.perf_counter() - comm_start

    with torch.no_grad():
      model.w -= lr * grad[:-1]
      model.b -= lr * grad[-1]

    metrics["compute_s"].append(time.perf_counter() - epoch_start - comm_time)
    metrics["communication_s"].append(comm_time)
    metrics["local_loss"].append(loss.item())

  return metrics


def main():
  args = parse_args()

  setup_start = time.perf_counter()
  with Communicator(args.mode) as comm:
    setup_time = time.perf_counter() - setup_start

    X, y = load_data(f"{args.train_prefix}_{comm.rank}.npz")
    model = LogRegression(X.shape[1])

    prepare_start = time.perf_counter()
    comm.prepare(X.shape[1] + 1)
    prepare_time = time.perf_counter() - prepare_start

    metrics = train(model, X, y, args.epochs, args.lr, comm)

    if comm.rank == 0:
      # An open file keeps the exact name; np.savez would append .npz to a path.
      with open(args.model_output, "wb") as f:
        np.savez(f, w=model.w.detach().numpy(), b=model.b.detach().numpy())

    if args.metrics_output:
      workers = comm.gather({
        "rank": comm.rank,
        "host": socket.gethostname(),
        "setup_s": setup_time,
        "prepare_s": prepare_time,
        **metrics,
      })
      if comm.rank == 0:
        with open(args.metrics_output, "w") as f:
          json.dump({
            "mode": args.mode,
            "workers": comm.size,
            "features": X.shape[1],
            "samples_per_worker": X.shape[0],
            "epochs": args.epochs,
            "strategy": comm.describe(),
            "per_worker": workers,
          }, f, indent=2)


if __name__ == "__main__":
  main()
