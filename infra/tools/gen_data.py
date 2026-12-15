"""Synthetic data in the assignment's format. Run it through launch.py so each
rank writes its own data/train_<rank>.npz; rank 0 also writes data/test.npz."""
import argparse
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--samples", type=int, default=1000, help="training samples per worker")
p.add_argument("--features", type=int, default=10_000)
p.add_argument("--test-samples", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--prefix", default="data/train")
p.add_argument("--test-file", default="data/test.npz")
args = p.parse_args()

rank = int(os.environ.get("OMPI_COMM_WORLD_RANK", 0))
w = np.random.default_rng(args.seed).standard_normal(args.features, dtype=np.float32)


def make(n, stream):
    rng = np.random.default_rng([args.seed, stream])
    X = rng.standard_normal((n, args.features), dtype=np.float32)
    return X, (X @ w > 0).astype(np.int64)


X, y = make(args.samples, rank + 1)
np.savez(f"{args.prefix}_{rank}.npz", X=X, y=y)
if rank == 0:
    X, y = make(args.test_samples, 0)
    np.savez(args.test_file, X=X, y=y)
print(f"rank {rank}: wrote {args.prefix}_{rank}.npz")
