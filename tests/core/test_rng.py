from __future__ import annotations

import numpy as np
import pytest
from numba import get_num_threads, set_num_threads

from propagator.core import BoundaryConditions, Propagator  # type: ignore


def make_simulator(seed: int | None, *, spotting: bool = False) -> Propagator:
    size = 64
    propagator = Propagator(
        veg=np.full((size, size), 5, dtype=np.int32),
        dem=np.zeros((size, size), dtype=np.float32),
        realizations=4,
        do_spotting=spotting,
        seed=seed,
        out_of_bounds_mode="ignore",
    )
    propagator.set_boundary_conditions(
        BoundaryConditions(
            time=0,
            moisture=np.full((size, size), 10.0, dtype=np.float32),
            wind_dir=np.full((size, size), 45.0, dtype=np.float32),
            wind_speed=np.full((size, size), 10.0, dtype=np.float32),
            ignitions=[(size // 2, size // 2)],
        )
    )
    return propagator


def run_simulation(seed: int | None, seconds: int = 4 * 3600) -> np.ndarray:
    propagator = make_simulator(seed)
    propagator.step(seconds=seconds)
    return propagator.get_arrival_time()


def test_same_seed_is_reproducible():
    first = run_simulation(seed=123)
    second = run_simulation(seed=123)
    assert (first != first[0]).any()  # realizations have distinct streams
    np.testing.assert_array_equal(first, second)


def test_different_seeds_diverge():
    first = run_simulation(seed=123)
    other = run_simulation(seed=987)
    assert (first != other).any()


def test_interleaved_simulators_have_independent_streams():
    first = make_simulator(seed=123)
    second = make_simulator(seed=123)
    for _ in range(2):
        first.step(seconds=1800)
        second.step(seconds=1800)
    np.testing.assert_array_equal(
        first.get_arrival_time(), second.get_arrival_time()
    )


def test_thread_count_does_not_change_seeded_evolution():
    threads = get_num_threads()
    if threads < 2:
        pytest.skip("requires at least two numba threads")
    parallel = run_simulation(seed=123)
    try:
        set_num_threads(1)
        serial = run_simulation(seed=123)
    finally:
        set_num_threads(threads)
    np.testing.assert_array_equal(parallel, serial)


def test_splitting_steps_preserves_spotting_and_spread():
    whole = make_simulator(seed=42, spotting=True)
    whole.step(seconds=5400)
    split = make_simulator(seed=42, spotting=True)
    split.step(seconds=1800)
    split.step(seconds=3600)
    assert whole.get_spotting_receiving().any()
    np.testing.assert_array_equal(
        whole.get_spotting_receiving(), split.get_spotting_receiving()
    )
    np.testing.assert_array_equal(
        whole.get_arrival_time(), split.get_arrival_time()
    )


def test_reseed_makes_rollback_deterministic():
    propagator = make_simulator(seed=42)
    propagator.step(seconds=3600)
    checkpoint = propagator.checkpoint()

    propagator.reseed(7)
    propagator.step(seconds=3600)
    first = propagator.get_arrival_time()

    propagator.restore(checkpoint)
    propagator.reseed(7)
    propagator.step(seconds=3600)
    second = propagator.get_arrival_time()

    np.testing.assert_array_equal(first, second)
