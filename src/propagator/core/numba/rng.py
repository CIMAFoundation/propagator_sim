"""Random streams for the JIT kernels."""

from __future__ import annotations

import numpy as np
from numba import get_num_threads, njit, prange, typeof  # type: ignore
from numba.typed import List  # type: ignore


def make_rngs(seed: int | None, realizations: int) -> List:
    """Spawn one independent stream per realization.

    Numba does not lock Generator draws. Keep the list read-only in the
    parallel loops and give each iteration exclusive use of its generator.
    """
    # SeedSequence requires nonnegative entropy. Accept signed seeds as before.
    if seed is not None:
        seed = int(seed)
        if seed < 0:
            seed %= 1 << 64
    parent = np.random.default_rng(seed)
    if realizations == 0:
        return List.empty_list(typeof(parent))
    return List(parent.spawn(realizations))


@njit(inline="always")
def random(rng: np.random.Generator | None) -> float:
    """Draw from the realization, or the legacy RNG for direct kernel calls."""
    return np.random.random() if rng is None else rng.random()


@njit(inline="always")
def lognormal(
    rng: np.random.Generator | None, mean: float, sigma: float
) -> float:
    if rng is None:
        return np.random.lognormal(mean, sigma)
    return rng.lognormal(mean, sigma)


@njit(cache=False, parallel=True)
def seed_rngs(seed: int) -> None:
    """Seed legacy thread-local RNGs for kernels called without streams.

    A parallel loop need not visit every worker. Propagator uses make_rngs
    instead so its streams never depend on worker scheduling.
    """
    n_threads = get_num_threads()
    for i in prange(n_threads):
        np.random.seed(seed + i)
