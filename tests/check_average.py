"""Started by test_average.py under mpirun: runs optimized mode with a given network."""
import json
import sys

import torch
import torch.distributed as dist

from comm import Communicator, OptimizedAverage

latency, transfer, expected_plan = json.loads(sys.argv[1])
if latency:
  OptimizedAverage._measure = lambda self, gradient_size: (latency, transfer)

with Communicator("optimized") as comm:
  for length in (1, 1001, 300_000):
    comm.prepare(length)
    if expected_plan:
      assert comm.describe()["plan"].startswith(expected_plan), comm.describe()["plan"]
    for epoch in range(3):
      gradients = [torch.randn(length, generator=torch.Generator().manual_seed(100 * epoch + r))
                   for r in range(comm.size)]
      result = gradients[comm.rank].clone()
      comm.average_(result)

      torch.testing.assert_close(result, torch.stack(gradients).mean(0), atol=1e-6, rtol=1e-5)
      copies = [torch.empty(length) for _ in range(comm.size)]
      dist.all_gather(copies, result)
      assert all(torch.equal(copies[0], c) for c in copies), "workers have different results"
