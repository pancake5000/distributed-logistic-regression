"""Planning on made-up measurements: no communication, times in milliseconds."""
import itertools

import pytest

from comm import find_groups, greedy_tree, make_plan, pairs_to_transfer, rounds_of_pairs


def network(layout, round_trips, inside=0.4, transfer=0.01):
  """layout "AAB" puts ranks 0 and 1 in region A; round_trips is {"AB": 100}."""
  def rtt(i, j):
    if i == j:
      return 0.0
    pair = "".join(sorted(layout[i] + layout[j]))
    return inside if pair[0] == pair[1] else round_trips[pair]

  ranks = range(len(layout))
  return ([[rtt(i, j) / 2 for j in ranks] for i in ranks],
          [[transfer if i != j else 0.0 for j in ranks] for i in ranks])


EQUAL = {a + b: 100 for a, b in itertools.combinations("ABCD", 2)}
CENTRAL_A = {"AB": 25, "AC": 105, "AD": 165, "BC": 125, "BD": 185, "CD": 205}


@pytest.mark.parametrize("layout, groups", [
  ("AAAA", [[0, 1, 2, 3]]),
  ("ABAB", [[0, 2], [1, 3]]),
  ("AAAAABCD", [[0, 1, 2, 3, 4], [5], [6], [7]]),
])
def test_groups_follow_measurements(layout, groups):
  assert find_groups(*network(layout, EQUAL)) == groups


def test_groups_when_only_bandwidth_differs():
  latency, _ = network("AAAA", {})
  transfer = [[0 if i == j else 5 if i // 2 == j // 2 else 80 for j in range(4)] for i in range(4)]
  assert find_groups(latency, transfer) == [[0, 1], [2, 3]]


def test_greedy_tree_is_a_star_when_latency_dominates():
  children, _ = greedy_tree(range(8), 0, *network("A" * 8, {}, transfer=0.001))
  assert children[0] == [1, 2, 3, 4, 5, 6, 7]


def test_greedy_tree_is_binomial_when_transfer_dominates():
  children, finish = greedy_tree(range(8), 0, *network("A" * 8, {}, transfer=17))
  assert len(children[0]) == 3
  assert finish == pytest.approx(3 * 17.2)


def test_slow_worker_does_not_become_leader():
  latency, transfer = network("AAAA", {}, transfer=10)
  for w in range(1, 4):
    transfer[0][w] = transfer[w][0] = 15
  _, plan, _ = make_plan(latency, transfer)
  assert plan.parent[0] is not None


def test_central_root_wins_when_distances_differ():
  groups, plan, predicted = make_plan(*network("AABBCCDD", CENTRAL_A))
  assert groups == [[0, 1], [2, 3], [4, 5], [6, 7]]
  assert plan.parent.index(None) in (0, 1)  # the root is in the central region A
  assert predicted == pytest.approx(165, rel=0.03)


def test_swap_wins_for_two_distant_groups_with_large_gradients():
  _, plan, predicted = make_plan(*network("AAAABBBB", EQUAL, transfer=16))
  assert plan.name == "leaders swap"
  assert 116 < predicted < 250


@pytest.mark.parametrize("layout", ["A", "AB", "ABC", "AAAAABCD", "AABBCCDD" * 2, "ABCDEFGH"])
@pytest.mark.parametrize("transfer", [0.01, 20])
def test_every_worker_is_reached_once(layout, transfer):
  distances = {a + b: 50 + 10 * k for k, (a, b) in enumerate(itertools.combinations("ABCDEFGH", 2))}
  _, plan, _ = make_plan(*network(layout, distances, transfer=transfer))
  tops = [w for w, p in enumerate(plan.parent) if p is None]
  assert tops == plan.swap if plan.swap else len(tops) == 1
  seen = list(tops)
  for w in seen:
    assert all(plan.parent[c] == w for c in plan.children[w])
    seen.extend(plan.children[w])
  assert sorted(seen) == list(range(len(layout)))


@pytest.mark.parametrize("size", [1, 2, 3, 7, 8])
def test_tournament_covers_every_pair_once(size):
  rounds = list(rounds_of_pairs(size))
  for pairs in rounds:
    players = [w for pair in pairs for w in pair]
    assert len(players) == len(set(players))
  met = sorted(tuple(sorted(pair)) for pairs in rounds for pair in pairs)
  assert met == list(itertools.combinations(range(size), 2))


@pytest.mark.parametrize("layout", ["A", "AAAA", "AB", "AAAABBBB", "AAAAABCD", "AABBCCDD", "ABCDABCD"])
def test_every_nearby_pair_and_every_link_is_measured_once(layout):
  latency, _ = network(layout, CENTRAL_A)
  groups = [[w for w, g in enumerate(layout) if g == name] for name in sorted(set(layout))]
  pairs = pairs_to_transfer(groups, latency)
  measured = sorted("".join(sorted(layout[i] + layout[j])) for i, j in pairs if layout[i] != layout[j])
  assert measured == ["".join(link) for link in itertools.combinations(sorted(set(layout)), 2)]
  nearby = sorted((i, j) for i, j in pairs if layout[i] == layout[j])
  assert nearby == [(i, j) for i, j in itertools.combinations(range(len(layout)), 2) if layout[i] == layout[j]]


def test_links_of_a_group_are_spread_over_its_workers():
  latency, _ = network("AAABBBCCCDDD", CENTRAL_A)
  groups = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
  far = [w for pair in pairs_to_transfer(groups, latency) if pair[0] // 3 != pair[1] // 3 for w in pair]
  assert len(far) == len(set(far)) == 12  # all six links at the same time
