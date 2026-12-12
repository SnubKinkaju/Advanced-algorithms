"""Optional, in-memory snapshots for teaching. Independent of benchmark trajectories."""

from collections.abc import Iterable


class SearchTrace:
    """Keep the start of a search, sparse checkpoints and all incumbent changes."""

    def __init__(self, first: int = 12):
        self.events = []
        self.seen = set()
        self.first = first
        self.visits = 0

    def sample(self, number: int) -> bool:
        return number <= self.first or number in (50, 100, 500, 1000, 10000, 100000, 1000000)

    def sample_next(self) -> bool:
        self.visits += 1
        return self.sample(self.visits)

    def record(self, action: str, selected: Iterable[int], **details) -> None:
        # Search paths and covers are usually mutated in place.
        self.events.append(dict(action=action, selected=list(selected), **details))
        self.seen.add(action)
