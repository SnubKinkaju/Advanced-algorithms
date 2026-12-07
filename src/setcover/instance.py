from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class Instance:
    name: str
    n: int
    m: int
    sets: tuple[tuple[int, ...], ...]
    covering: tuple[tuple[int, ...], ...]

    @cached_property
    def masks(self) -> tuple[int, ...]:
        # Each set is written into a byte buffer, then converted to an int once.
        # Summing 1 << e would rebuild a large int at every addition,
        # which costs O(n) per element and is very slow when n is large.
        nbytes = (self.n + 7) // 8
        out = []
        for s in self.sets:
            buf = bytearray(nbytes)
            for e in s:
                buf[e >> 3] |= 1 << (e & 7)
            out.append(int.from_bytes(buf, "little"))
        return tuple(out)

    @property
    def density(self) -> float:
        return sum(len(s) for s in self.sets) / (self.n * self.m)


def make_instance(name: str, n: int, sets: list[list[int]]) -> Instance:
    clean_sets = [tuple(sorted(set(s))) for s in sets]
    covering = [[] for _ in range(n)]
    for j, s in enumerate(clean_sets):
        for e in s:
            if e < 0 or e >= n:
                raise ValueError(f"element {e} of set {j} is outside 0..{n - 1}")
            covering[e].append(j)
    return Instance(
        name=name,
        n=n,
        m=len(clean_sets),
        sets=tuple(clean_sets),
        covering=tuple(tuple(c) for c in covering),
    )


def shuffle_order(m: int, k: int) -> tuple[int, ...]:
    """Order of the subsets in shuffle k, as defined in the data contract.

    Subset j of the shuffled instance is subset perm[j] of the file.
    Shuffle 0 is the order of the file.
    """
    if k < 0:
        raise ValueError(f"shuffle must be 0 or more, got {k}")
    if k == 0:
        return tuple(range(m))
    return tuple(int(j) for j in np.random.default_rng(k).permutation(m))


def shuffle_instance(inst: Instance, k: int) -> tuple[Instance, tuple[int, ...]]:
    """Return shuffle k of an instance and its order perm.

    A cover found on the shuffled instance is written in the file order with
    [perm[j] for j in selected]. The masks are not built here: they are built
    on first use, from the shuffled sets.
    """
    perm = shuffle_order(inst.m, k)
    if k == 0:
        return inst, perm
    return make_instance(inst.name, inst.n, [inst.sets[j] for j in perm]), perm