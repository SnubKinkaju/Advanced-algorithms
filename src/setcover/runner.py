import time
from pathlib import Path

import numpy as np

from setcover.instance import Instance
from setcover.io import read_instance
from setcover.registry import METHODS
from setcover.result import verify


def _check_method(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, available: {sorted(METHODS)}")


def run_instance(method: str, inst: Instance, seed: int, time_limit: float, **params) -> dict:
    """Run a method on an instance that is already built, and verify its result.

    The time covers the method only. The masks are built before the clock
    starts if they are not built yet. The result is verified on the instance
    the method saw, so the selected indices are those of inst.
    """
    _check_method(method)
    _ = inst.masks
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    res = METHODS[method](inst, time_limit, rng, **params)
    elapsed = time.perf_counter() - start
    # The optional observer is not a solver parameter or a serializable result.
    params.pop("trace", None)
    valid = True
    error = None
    try:
        verify(inst, res)
    except ValueError as e:
        valid = False
        error = str(e)
    return {
        "method": method,
        "instance": inst.name,
        "n": inst.n,
        "m": inst.m,
        "seed": seed,
        "time_limit": time_limit,
        "params": params,
        "size": res.size,
        "status": res.status,
        "timed_out": res.timed_out,
        "lower_bound": res.lower_bound,
        "nodes": res.nodes,
        "extra": res.extra,
        "time": elapsed,
        "valid": valid,
        "error": error,
        "selected": res.selected,
    }


def run_one(method: str, instance_path: str | Path, seed: int, time_limit: float, **params) -> dict:
    _check_method(method)
    setup_start = time.perf_counter()
    inst = read_instance(instance_path)
    # The masks are built on first use. Build them here, before the clock
    # starts, so that methods using masks are not charged for preparing the
    # data (about 0.5 s on sts/data.2187), like the reading of the file.
    _ = inst.masks
    setup_time = time.perf_counter() - setup_start
    record = run_instance(method, inst, seed, time_limit, **params)
    # Same keys, in the same order, as before run_instance existed.
    keys = list(record)
    keys.insert(keys.index("time") + 1, "setup_time")
    record["setup_time"] = setup_time
    return {key: record[key] for key in keys}
