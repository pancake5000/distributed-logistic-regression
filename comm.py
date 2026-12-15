"""Gradient synchronization between workers.

The training code only calls `average_`; how the mean is computed depends on the
communication mode chosen when the Communicator is created.
"""
import sys
import traceback

import torch.distributed as dist
from mpi4py import MPI

MODES = ("torch", "optimized")


class Communicator:
  """Use as a context manager, so that one failing worker stops the whole run."""

  def __init__(self, mode):
    # MPI only tells us who we are; gradients travel over gloo.
    self.rank = MPI.COMM_WORLD.Get_rank()
    self.size = MPI.COMM_WORLD.Get_size()

    if mode == "torch":
      self._average = self._torch_average
    else:
      sys.exit(f"--mode {mode} is not implemented yet" if self.rank == 0 else 1)

    # MASTER_ADDR and MASTER_PORT come from the environment.
    dist.init_process_group("gloo", rank=self.rank, world_size=self.size)

  def average_(self, grad):
    """Replace the full gradient, in place, with its mean over all workers."""
    self._average(grad)

  def _torch_average(self, grad):
    dist.all_reduce(grad, op=dist.ReduceOp.SUM)
    grad /= self.size

  def gather(self, obj):
    """Return every worker's object, ordered by rank, on rank 0 and None elsewhere."""
    objects = [None] * self.size if self.rank == 0 else None
    dist.gather_object(obj, objects, dst=0)
    return objects

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc, tb):
    if exc_type is not None:
      # A normal exit would wait in MPI_Finalize for workers that are waiting for us.
      traceback.print_exception(exc_type, exc, tb)
      sys.stderr.flush()
      MPI.COMM_WORLD.Abort(1)
    dist.destroy_process_group()
