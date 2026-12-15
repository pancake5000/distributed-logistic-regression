"""Cluster check: gloo all_reduce is correct, and round-trip time from rank 0."""
import os
import socket
import time

import torch
import torch.distributed as dist

rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
size = int(os.environ["OMPI_COMM_WORLD_SIZE"])
dist.init_process_group("gloo", rank=rank, world_size=size)

t = torch.full((1_000_001,), float(rank))
dist.all_reduce(t)
assert torch.all(t == size * (size - 1) / 2), "all_reduce returned a wrong sum"

dist.barrier()
start = time.perf_counter()
for _ in range(5):
    dist.all_reduce(t)
elapsed = (time.perf_counter() - start) / 5

ping = torch.zeros(1)
rtts = []
for peer in range(1, size):
    if rank == 0:
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            dist.send(ping, peer)
            dist.recv(ping, peer)
            samples.append(time.perf_counter() - start)
        rtts.append(min(samples) * 1000)
    elif rank == peer:
        for _ in range(5):
            dist.recv(ping, 0)
            dist.send(ping, 0)

names = [None] * size
dist.all_gather_object(names, socket.gethostname())
if rank == 0:
    for peer, rtt in enumerate(rtts, start=1):
        print(f"rank 0 ({names[0]}) <-> rank {peer} ({names[peer]}): {rtt:.2f} ms")
    print(f"all_reduce of 4 MB over {size} workers: {elapsed * 1000:.1f} ms")
    print("OK")
dist.destroy_process_group()
