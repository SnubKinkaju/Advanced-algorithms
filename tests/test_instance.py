import dataclasses
from pathlib import Path

import numpy as np
import pytest

from setcover.generator import generate
from setcover.instance import make_instance, shuffle_instance, shuffle_order
from setcover.io import read_instance
from setcover.registry import METHODS
from setcover.result import Result, verify

BENCHMARKS = Path(__file__).resolve().parents[1] / "data" / "benchmarks"
BENCHMARK_FILES = sorted(p for p in BENCHMARKS.glob("*/*") if p.name != "SOURCE.md")


def test_toy_instance():
    inst = make_instance("toy", 4, [[0, 1], [1, 2, 2], [2, 3]])
    assert inst.m == 3
    assert inst.sets == ((0, 1), (1, 2), (2, 3))
    assert inst.covering == ((0,), (0, 1), (1, 2), (2,))
    assert inst.masks == (0b11, 0b110, 0b1100)


def test_instance_is_frozen():
    inst = make_instance("toy", 4, [[0, 1], [1, 2], [2, 3]])
    with pytest.raises(dataclasses.FrozenInstanceError):
        inst.n = 5


def test_element_out_of_range():
    with pytest.raises(ValueError):
        make_instance("bad", 3, [[0, 3]])


def test_masks_match_the_definition_on_generated_instances():
    for seed in range(20):
        inst = generate(n=40, m=30, p=0.2, seed=seed)
        assert inst.masks == tuple(sum(1 << e for e in s) for s in inst.sets)


def test_masks_with_elements_on_byte_boundaries():
    inst = make_instance("edges", 17, [[0], [7], [8], [15], [16], [0, 7, 8, 15, 16]])
    assert inst.masks == (1, 1 << 7, 1 << 8, 1 << 15, 1 << 16, 0b11000000110000001)


def test_benchmark_list_is_complete():
    assert len(BENCHMARK_FILES) == 26


@pytest.mark.parametrize("path", BENCHMARK_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_masks_match_the_sets_on_benchmarks(path):
    # Read the bits back from the binary string, which costs O(n) per mask.
    inst = read_instance(path)
    assert len(inst.masks) == inst.m
    for s, mask in zip(inst.sets, inst.masks):
        bits = bin(mask)[2:][::-1]
        assert tuple(i for i, b in enumerate(bits) if b == "1") == s

def test_shuffle_order_follows_the_contract():
    for m, k in ((1, 1), (7, 3), (40, 11), (1000, 5)):
        assert shuffle_order(m, k) == tuple(int(j) for j in np.random.default_rng(k).permutation(m))
    assert shuffle_order(6, 0) == (0, 1, 2, 3, 4, 5)


def test_shuffle_order_is_stable():
    # Values computed with NumPy 2.5.3. If this test fails, the installed NumPy
    # draws other permutations, and shuffled runs made before no longer match.
    assert shuffle_order(10, 1) == (8, 4, 7, 0, 1, 2, 5, 9, 6, 3)
    assert shuffle_order(10, 11) == (8, 5, 6, 1, 9, 3, 4, 2, 7, 0)


def test_negative_shuffle_is_refused():
    with pytest.raises(ValueError):
        shuffle_order(5, -1)


def test_shuffled_subset_j_is_subset_perm_j_of_the_file():
    inst = generate(n=30, m=25, p=0.2, seed=3)
    shuffled, perm = shuffle_instance(inst, 4)
    assert (shuffled.name, shuffled.n, shuffled.m) == (inst.name, inst.n, inst.m)
    assert all(shuffled.sets[j] == inst.sets[perm[j]] for j in range(inst.m))
    assert all(shuffled.masks[j] == inst.masks[perm[j]] for j in range(inst.m))
    for e, subsets in enumerate(shuffled.covering):
        assert sorted(perm[j] for j in subsets) == list(inst.covering[e])


def test_shuffle_zero_is_the_file():
    inst = generate(n=30, m=25, p=0.2, seed=3)
    shuffled, perm = shuffle_instance(inst, 0)
    assert shuffled is inst
    assert perm == tuple(range(inst.m))


def test_greedy_on_cyc9_matches_the_protocol():
    # The protocol reports 816 subsets on the file order and 917 to 936 on
    # shuffles 1 to 10. Every cover, written back in the file order, is valid.
    inst = read_instance(BENCHMARKS / "cyc" / "scpcyc09.txt")
    sizes = []
    for k in range(11):
        shuffled, perm = shuffle_instance(inst, k)
        res = METHODS["greedy"](shuffled, 10.0, np.random.default_rng(1000 + k))
        selected = [perm[j] for j in res.selected]
        verify(inst, Result(selected=selected, size=len(selected), status=res.status))
        sizes.append(res.size)
    assert sizes[0] == 816
    assert min(sizes[1:]) == 917 and max(sizes[1:]) == 936
