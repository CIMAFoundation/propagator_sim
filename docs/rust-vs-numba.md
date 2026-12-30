# Rust vs numba Core

PROPAGATOR ships two interchangeable simulation cores behind the same public
interface:

- the **numba core** (`propagator.core`) — the reference implementation,
  pure Python with numba-JIT-compiled kernels; always available.
- the **Rust core** (`propagator-core`) — a native implementation exposed to
  Python as the `propagator_rust` extension and driven through the
  `propagator.rust_core` adapter; opt-in, requires building a wheel.

Both drive the identical model and produce the same maps and statistics.
This page covers how they differ and how to choose; for the mechanics they
share (tiling, front heaps, domain growth, freezing) see
[Core Internals](core-internals.md), and for the full engine specification
see the [Rust Core Specification](rust-core-spec.md).

## Same behaviour, different engine

The cores agree on the observable model. Given the same inputs they produce
statistically equivalent outputs — burn probabilities, arrival times, rate
of spread and intensity maps all match to Monte-Carlo noise. They are **not**
bitwise-identical to each other, and are not meant to be: each draws from an
independent random-number stream, so individual realizations differ while
the ensemble statistics converge. Bitwise cross-core parity is an explicit
non-goal.

Fuel definitions are supplied to both cores in the same **config units**
(rate of spread `v0` in m/h, humidity in percent); each core applies the
identical internal conversions (`÷60`, `÷100`), so a given fuel table means
the same thing to both.

| | numba core | Rust core |
| --- | --- | --- |
| Language / runtime | Python + numba JIT | native (Rust), via PyO3 |
| Availability | always installed | build the `propagator_rust` wheel |
| Per-realization state | slices of shared N-D arrays | independent owned structures |
| Front-heap growth | preallocate + *suspend-and-regrow* | grow `Vec`s on demand |
| RNG | one per **realization** | one per **realization** |
| Reproducibility | independent of thread count | independent of thread count |
| Parallelism | numba `prange` over realizations | scoped OS threads over realizations |
| First-step latency | includes JIT warm-up | none |

## Reproducibility and threading

Both cores give each realization its own random stream. For the same
inputs, seed, core and environment, a seeded run is bitwise reproducible
across thread counts. Splitting a `step` into smaller windows preserves
each realization's draw order if the model inputs at each event stay the
same. In particular, a change in when action moisture decays can still
affect the spread probabilities.

The **numba core** spawns a NumPy `Generator` for each realization. Spread,
spotting and extinguishing draw from that generator even when a different
worker picks up the realization. The **Rust core** derives each stream
from the seed and the realization index. Exact sequences can differ
between cores and across versions.

Neither core captures RNG state in a checkpoint. To replay a continuation,
call `reseed()` with the same seed before both the original continuation
and its replay. See [Reproducibility](checkpoints.md#reproducibility).

### Earlier numba results

The old numba implementation shared a random stream among realizations
on each thread. Changing the thread count or splitting a window could
change the draw order. These measurements with 8 realizations, reported
in `62e571d`, apply only to the old per-thread implementation.

| threads | split windows bitwise-equal to one window? |
|---:|---|
| 1 | no |
| 4 | no |
| 8 | yes |

## Performance

Both cores allocate on demand, so memory scales with burned area rather than
grid size in either case. The Rust core additionally trims peak RSS (owned
per-realization pools, no shared over-allocation) and removes JIT warm-up
from the first step.

Measurements on the development machine before the numba RNG change — a homogeneous
1000×1000 grassland grid, 100 realizations, 12 simulated hours, point
ignition, spotting disabled, fixed seed, via `benchmarks/compare_cores.py`
(numba JIT warm-up excluded from the timed loop):

| Mode | Core | Timed loop | Peak RSS | Output fold |
| --- | ---: | ---: | ---: | ---: |
| default threads | numba | 5.846 s | 618.8 MB | 0.534 s |
| default threads | Rust | 0.205 s | 465.3 MB | 0.027 s |
| single thread | numba | 2.154 s | 625.5 MB | 0.498 s |
| single thread | Rust | 1.485 s | 458.0 MB | 0.026 s |

In this scenario the Rust core reduced peak RSS by ~150–170 MB and ran ~1.45×
faster in the controlled single-thread run; the larger default-thread gap
also reflects thread-pool configuration differences between numba/OpenMP and
the Rust core. Treat the numbers as indicative — they are workload- and
machine-dependent — and re-run `benchmarks/compare_cores.py` for your own.

## Selecting a core

**From the CLI** — pass `--core`:

```bash
propagator run ...                 # numba (default)
propagator run ... --core rust     # Rust (requires the wheel)
```

**Programmatically** — the Rust adapter is a keyword-for-keyword drop-in for
the numba `Propagator`; switch the import:

```python
# numba core
from propagator.core import Propagator

# Rust core (identical constructor and methods)
from propagator.rust_core import Propagator
```

The adapter marshals NumPy arrays to and from the native core and re-raises
its out-of-bounds condition as the same `PropagatorOutOfBoundsError` the
numba core uses, so `expand()` / `checkpoint()` growth loops work unchanged.

## Building the Rust core

The native extension is not installed by default. Build and install the
wheel into the project virtualenv with:

```bash
./rust/build.sh
```

The script runs `maturin` against the project's `.venv` (working around the
interpreter-selection conflict when both `CONDA_PREFIX` and `VIRTUAL_ENV` are
set) and installs the resulting `propagator_rust` wheel. Until it is built,
`--core rust` and `from propagator.rust_core import Propagator` raise an
`ImportError` pointing back to this script.

## When to use which

- **numba** — the default. Zero extra setup, always present, and the
  reference for correctness. Best for interactive/exploratory work,
  development, and any environment where building a native wheel is
  inconvenient.
- **Rust** — for throughput and memory-bound runs on large grids, many
  realizations, long horizons and batch/operational pipelines. Requires
  building the wheel once.

Both honour the same checkpoints, domain growth and freezing semantics, so
you can develop against numba and deploy on Rust without changing your
driver code.
