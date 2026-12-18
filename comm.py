"""Gradient synchronization between workers.

The training code only calls `prepare` once and `average_` in every epoch; how the
mean is computed depends on the communication mode.

Torch mode calls torch.distributed.all_reduce. Optimized mode works like this:

  1. Measure the round trip of every pair and the transfer time of a full gradient: for
     every pair of nearby workers, but only once for each link between distant ones.
  2. Split the workers into groups at the largest jump in those times.
  3. Build a tree inside each group, greedily, and choose the group's leader.
  4. Predict the epoch time of every way to connect the leaders; keep the fastest.
  5. In every epoch, sum gradients up the trees, combine the groups' sums between the
     leaders, and send the total back down. Every message is one full gradient.

Two matrices describe the network, both in seconds and indexed [from][to]:
  latency   time a message travels: half of the round trip
  transfer  time a worker is busy sending or receiving one full gradient
"""
import itertools
import statistics
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from mpi4py import MPI

MODES = ("torch", "optimized")

# TCP speeds up over the first large transfers: on a 165 ms link we saw 3.8 s, 0.8 s and
# then a steady 0.2 s. Training runs at the steady speed, so the first ones are ignored.
WARMUPS = 2
REPEATS = 3
MIN_JUMP = 2.0  # slow pairs must be at least this many times slower than fast ones
MAX_GROUPS_FOR_ALL_TREES = 5  # 125 trees x 5 roots; beyond that only stars are tried


# --- Planning: pure functions, no communication ------------------------------------


@dataclass
class Plan:
  """Who exchanges full gradients with whom. Lists are indexed by rank."""
  name: str
  parent: list  # None for workers without a parent
  children: list  # in the order in which the result is sent to them
  swap: list = field(default_factory=list)  # leaders that exchange sums directly


def find_groups(latency, transfer):
  """Split workers where the time to send one full gradient jumps the most."""
  size = len(latency)
  pairs = sorted(
    (2 * latency[i][j] + transfer[i][j], i, j) for i in range(size) for j in range(i + 1, size))
  jumps = [(slow[0] / fast[0], k + 1) for k, (fast, slow) in enumerate(itertools.pairwise(pairs))]
  jump, fast_pairs = max(jumps, default=(1.0, 0), key=lambda x: x[0])
  if jump < MIN_JUMP:
    return [list(range(size))]

  # Workers connected by fast pairs, directly or through others, are one group.
  group_of = list(range(size))
  for _, i, j in pairs[:fast_pairs]:
    old, new = group_of[j], group_of[i]
    group_of = [new if g == old else g for g in group_of]
  groups = {}
  for rank, g in enumerate(group_of):
    groups.setdefault(g, []).append(rank)
  return list(groups.values())


def greedy_tree(group, leader, latency, transfer):
  """Repeatedly choose the transfer that would finish first.

  Returns {worker: children in sending order} and the time until everyone has the result.
  """
  free = {leader: 0.0}  # when each worker that has the result can send next
  children = {w: [] for w in group}
  waiting = [w for w in group if w != leader]
  finish = 0.0
  while waiting:
    arrival, sender, receiver = min(
      (free[i] + transfer[i][j] + latency[i][j], i, j) for i in free for j in waiting)
    children[sender].append(receiver)
    waiting.remove(receiver)
    free[sender] += transfer[sender][receiver]
    free[receiver] = arrival
    finish = max(finish, arrival)
  return children, finish


def choose_leader(group, latency, transfer):
  """Try every worker: its tree inside the group plus its average link to the outside."""
  outside = [w for w in range(len(latency)) if w not in group]

  def cost(leader):
    _, finish = greedy_tree(group, leader, latency, transfer)
    links = [latency[leader][w] + transfer[leader][w] for w in outside]
    return finish + (statistics.mean(links) if links else 0.0), leader

  return min(group, key=cost)


def leader_trees(leaders):
  """Yield (root, {leader: parent}) for every tree, or only for stars if there are too many."""
  for root in leaders:
    others = [x for x in leaders if x != root]
    if len(leaders) > MAX_GROUPS_FOR_ALL_TREES:
      yield root, {x: root for x in others}
      continue
    for parents in itertools.product(leaders, repeat=len(others)):
      parent = dict(zip(others, parents))
      if all(_reaches(x, root, parent) for x in others):
        yield root, parent


def _reaches(x, root, parent):
  for _ in range(len(parent)):
    x = parent[x]
    if x == root:
      return True
  return False


def build_plan(name, group_trees, leader_parent, latency, swap=()):
  """Join the trees inside the groups with the tree between the leaders."""
  size = len(latency)
  parent = [None] * size
  children = [[] for _ in range(size)]
  for tree in group_trees:
    for w, kids in tree.items():
      children[w] = list(kids)
      for c in kids:
        parent[c] = w

  def longest_path(x):
    return max((latency[x][c] + longest_path(c) for c, p in leader_parent.items() if p == x), default=0.0)

  # Other leaders are served before the own group, the farthest one first.
  for p in set(leader_parent.values()):
    far = [c for c, q in leader_parent.items() if q == p]
    far.sort(key=lambda c: (-latency[p][c] - longest_path(c), c))
    children[p] = far + children[p]
  for c, p in leader_parent.items():
    parent[c] = p
  return Plan(name, parent, children, sorted(swap))


def predict(plan, latency, transfer, epochs=12, warmup=4):
  """Predict the seconds per synchronization by playing the plan through.

  Gloo sends data only after the receiver has announced that it is ready, which it
  does at the start of its epoch. Several epochs are needed because workers finish one
  at different moments, and so start the next at different moments.
  """
  size = len(latency)
  order = [w for w in range(size) if plan.parent[w] is None]
  for w in order:  # grows while iterating: parents always come before their children
    order.extend(plan.children[w])

  start = [0.0] * size
  for epoch in range(epochs):
    if epoch == warmup:
      warm = max(start)
    sending = list(start)  # when each worker can send its next message
    received = list(start)  # when each worker has handled its latest message

    def message(i, j):
      begin = max(sending[i], start[j] + latency[j][i])
      sending[i] = begin + transfer[i][j]
      received[j] = max(received[j], begin + latency[i][j]) + transfer[i][j]

    for w in reversed(order):
      sending[w] = max(sending[w], received[w])
      if plan.parent[w] is not None:
        message(w, plan.parent[w])
    for i, j in itertools.permutations(plan.swap, 2):
      message(i, j)
    for w in order:
      sending[w] = max(sending[w], received[w])
      for c in plan.children[w]:
        message(w, c)
    start = [max(s, r) for s, r in zip(sending, received)]
  return (max(start) - warm) / (epochs - warmup)


def make_plan(latency, transfer):
  """Return the groups, the fastest plan and its predicted seconds per synchronization."""
  groups = find_groups(latency, transfer)
  leaders = [choose_leader(g, latency, transfer) for g in groups]
  trees = [greedy_tree(g, x, latency, transfer)[0] for g, x in zip(groups, leaders)]

  plans = [build_plan(f"tree with root {root}", trees, parent, latency)
           for root, parent in leader_trees(leaders)]
  if len(leaders) > 1:
    plans.append(build_plan("leaders swap", trees, {}, latency, swap=leaders))
  predictions = [predict(p, latency, transfer) for p in plans]
  best = min(range(len(plans)), key=lambda k: predictions[k])
  return groups, plans[best], predictions[best]


def rounds_of_pairs(size):
  """Round-robin tournament: every pair meets once, nobody is in two pairs at a time."""
  players = list(range(size)) + ([None] if size % 2 else [])
  for _ in range(len(players) - 1):
    half = len(players) // 2
    yield [(a, b) for a, b in zip(players[:half], reversed(players[half:])) if a is not None and b is not None]
    players = [players[0], players[-1]] + players[1:-1]


def pairs_to_transfer(groups, latency):
  """Choose the pairs that measure a full gradient, in an order that keeps workers busy.

  Inside a group every pair is measured. Between two groups one pair is enough, since
  all the others use the same long link. Spreading those pairs over the workers of a
  group lets its links be measured at the same time.
  """
  busy = [0.0] * len(latency)
  pairs = []
  # The longest links take the most time, so they are handed out first.
  links = sorted(itertools.combinations(groups, 2), key=lambda link: -latency[link[0][0]][link[1][0]])
  for link in links:
    i, j = (min(group, key=lambda w: busy[w]) for group in link)
    busy[i] = busy[j] = max(busy[i], busy[j]) + latency[i][j]
    pairs.append((min(i, j), max(i, j)))
  for group in groups:
    for pairs_at_once in rounds_of_pairs(len(group)):
      pairs.extend((group[min(a, b)], group[max(a, b)]) for a, b in pairs_at_once)
  return pairs


# --- Communication -------------------------------------------------------------------


class TorchAverage:
  """Baseline: the all-reduce that comes with PyTorch."""

  def __init__(self, rank, size):
    self.size = size

  def prepare(self, gradient_size):
    pass

  def average_(self, grad):
    dist.all_reduce(grad, op=dist.ReduceOp.SUM)
    grad /= self.size

  def describe(self):
    return {}


class OptimizedAverage:
  """Our topology-aware all-reduce."""

  def __init__(self, rank, size):
    self.rank = rank
    self.size = size

  def prepare(self, gradient_size):
    latency, transfer = self._measure(gradient_size)
    # Everyone has exactly the same numbers, and so arrives at the same plan.
    self.groups, self.plan, self.predicted = make_plan(latency, transfer)
    self.latency, self.transfer = latency, transfer

    self.parent = self.plan.parent[self.rank]
    self.children = self.plan.children[self.rank]
    self.others = [x for x in self.plan.swap if x != self.rank] if self.rank in self.plan.swap else []
    sources = self.children + self.others + ([self.parent] if self.parent is not None else [])
    self.buffers = {w: torch.empty(gradient_size, dtype=torch.float32) for w in sources}

  def average_(self, grad):
    incoming = {w: dist.irecv(buffer, w) for w, buffer in self.buffers.items()}

    def receive(w):
      incoming[w].wait()
      return self.buffers[w]

    # Up: add the sums of the children. The last child to be served is the first to finish.
    total = grad.clone()
    for c in reversed(self.children):
      total += receive(c)

    if self.others:
      # Every leader adds in rank order, so that all get bitwise the same result.
      sends = [dist.isend(total, x) for x in self.others]
      sums = [total if x == self.rank else receive(x) for x in self.plan.swap]
      result = sums[0].clone()
      for s in sums[1:]:
        result += s
      for s in sends:
        s.wait()
    elif self.parent is not None:
      dist.send(total, self.parent)
      result = receive(self.parent)
    else:
      result = total

    # Down: pass the result on.
    for s in [dist.isend(result, c) for c in self.children]:
      s.wait()
    torch.div(result, self.size, out=grad)

  def describe(self):
    return {
      "plan": self.plan.name,
      "groups": self.groups,
      "parent": self.plan.parent,
      "swap": self.plan.swap,
      "predicted_s": self.predicted,
      "latency_s": self.latency,
      "transfer_s": self.transfer,
    }

  def _measure(self, gradient_size):
    """Return the latency and transfer matrices, identical on every worker."""
    size = self.size
    others = [w for w in range(size) if w != self.rank]

    # Pings are tiny and hardly disturb each other: one thread per worker, all at once.
    row = [0.0] * size
    with ThreadPoolExecutor(max(len(others), 1)) as pool:
      for w, times in zip(others, pool.map(lambda w: self._bounce(w, 1), others)):
        row[w] = min(times)  # disturbances only ever add to a ping
    rows = self._share(row)
    # The lower rank of a pair sends first, so only its time is a full round trip.
    latency = [[rows[min(i, j)][max(i, j)] / 2 for j in range(size)] for i in range(size)]

    # Full gradients would slow each other down: one at a time for every worker.
    nearby = find_groups(latency, [[0.0] * size for _ in range(size)])
    pairs = pairs_to_transfer(nearby, latency)
    row = [0.0] * size
    for i, j in pairs:
      if self.rank in (i, j):
        other = j if self.rank == i else i
        # One disturbed transfer does not move the median.
        row[other] = statistics.median(self._bounce(other, gradient_size))
    rows = self._share(row)

    group_of = {w: group for group in nearby for w in group}
    transfer = [[0.0] * size for _ in range(size)]
    for i, j in pairs:
      # There and back is two transfers; links are assumed to be symmetric.
      seconds = max(rows[i][j] / 2 - latency[i][j], 1e-7)
      same_link = [(i, j)] if group_of[i] is group_of[j] else itertools.product(group_of[i], group_of[j])
      for a, b in same_link:
        transfer[a][b] = transfer[b][a] = seconds
    return latency, transfer

  def _share(self, row):
    """Send our row of numbers directly to everyone; return the rows of all workers."""
    rows = [torch.tensor(row, dtype=torch.float64) for _ in range(self.size)]
    mine = torch.tensor(row, dtype=torch.float64)
    others = [w for w in range(self.size) if w != self.rank]
    for work in [dist.irecv(rows[w], w) for w in others] + [dist.isend(mine, w) for w in others]:
      work.wait()
    return [r.tolist() for r in rows]

  def _bounce(self, other, length):
    """Send a message there and back; return the times, without the warm-ups."""
    out, back = torch.zeros(length), torch.empty(length)
    times = []
    for _ in range(WARMUPS + REPEATS):
      incoming = dist.irecv(back, other)
      begin = time.perf_counter()
      if self.rank < other:
        dist.send(out, other)
        incoming.wait()
      else:
        incoming.wait()
        dist.send(out, other)
      times.append(time.perf_counter() - begin)
    return times[WARMUPS:]


class Communicator:
  """Use as a context manager, so that one failing worker stops the whole run."""

  def __init__(self, mode):
    # MPI only tells us who we are; gradients travel over gloo.
    self.rank = MPI.COMM_WORLD.Get_rank()
    self.size = MPI.COMM_WORLD.Get_size()
    # MASTER_ADDR and MASTER_PORT come from the environment.
    dist.init_process_group("gloo", rank=self.rank, world_size=self.size)
    strategy = {"torch": TorchAverage, "optimized": OptimizedAverage}[mode]
    self._strategy = strategy(self.rank, self.size)

  def prepare(self, gradient_size):
    """Call once before training with the length of the full gradient, |w| + 1."""
    self._strategy.prepare(gradient_size)

  def average_(self, grad):
    """Replace the full gradient, in place, with its mean over all workers."""
    self._strategy.average_(grad)

  def describe(self):
    """Return what the strategy found out and decided, for the metrics file."""
    return self._strategy.describe()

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
