# Checkpoints, Rollback & Domain Growth

This page covers the machinery for long and large simulations: state
snapshots, rollback, growing the domain at runtime, deterministic
seeding, and freezing burned-out interior tiles to disk.

The simulator can snapshot its complete dynamic state into an immutable
`PropagatorCheckpoint`. A checkpoint supports three workflows:

- **Rollback** — restore a running simulation to an earlier point in place.
- **Persistence** — save the state to disk and resume it in another process.
- **Domain growth** — resume the state on a larger grid when the fire
  reaches a boundary, enabling effectively unbounded simulations driven by
  a wrapper that loads terrain data on demand.

A checkpoint captures the simulation clock, the per-realization front event
heaps, the block-sparse tile state (burn flags, spotting flags, arrival
time, rate of spread, fireline intensity), the weather fields, the current
vegetation (including any `vegetation_changes` applied so far), the
firefighting action moisture, and the pending boundary-condition queue.
Front heaps and tile pools are stored trimmed, so checkpoint size scales
with the active front and burned area — not with the grid.

What a checkpoint does **not** capture:

- `fuels`, `p_time_fn` and `p_moist_fn` — these contain JIT-compiled
  functions and must be passed again when rebuilding a simulator.
- The random number generator state. To replay a continuation, call
  `reseed()` with the same seed at the start of each branch (see
  [Reproducibility](#reproducibility)).

## Rollback

```python
sim.step(seconds=3600)
cp = sim.checkpoint()          # immutable, isolated snapshot

sim.step(seconds=7200)         # keep simulating...

sim.restore(cp)                # ...and roll back to the snapshot
sim.step(seconds=7200)         # explore an alternative evolution
sim.restore(cp)                # a checkpoint can be restored many times
```

`restore()` requires the same grid shape and origin; use
`Propagator.from_checkpoint` to move a checkpoint to a different domain.

## Saving and loading

```python
from propagator.core import Propagator, PropagatorCheckpoint

cp = sim.checkpoint()
cp.save("run-042.npz")                      # compressed npz

cp = PropagatorCheckpoint.load("run-042.npz")
sim = Propagator.from_checkpoint(cp)        # same domain, same origin
sim.step(seconds=3600)
```

Pass `fuels`, `p_time_fn` and `p_moist_fn` to `from_checkpoint` if the
original simulation used non-default ones.

## World coordinates

Every simulator is anchored in an absolute *world* cell coordinate system:
`origin=(row, col)` is the world position of local cell `(0, 0)`, and
`world_bounds()` returns the inclusive world bounds of the grid. Local and
world coordinates coincide for the default `origin=(0, 0)`.

The origin is what allows a checkpoint taken on one grid to be re-anchored
onto another: state is transferred where the world coordinates overlap.

## Reproducibility

Pass `seed=` at construction to give each realization its own repeatable
random stream. Calling `reseed()` resets all streams on that simulator.

```python
sim = Propagator(veg=veg, dem=dem, realizations=100, seed=42)
```

With the same inputs, seed, core and environment, changing the thread
count leaves the results bitwise identical. Splitting a `step` preserves
the random streams when the model inputs at each event stay the same.
Exact results can change across versions or cores.
In particular, the numba core now draws different sequences from the
old per-thread implementation for the same seed.

Restoring a checkpoint does not rewind the streams. For repeatable
what-if runs, seed the first continuation as well as each replay.

```python
cp = sim.checkpoint()
sim.reseed(7); sim.step(seconds=3600)   # evolution A

sim.restore(cp)
sim.reseed(7); sim.step(seconds=3600)   # bitwise identical to A

sim.restore(cp)
sim.reseed(8); sim.step(seconds=3600)   # an independent evolution
```

## Growing the domain

There are two growth paths:

- **`expand(veg, dem, origin)`** — grows the live simulator in place.
  This is the cheap path for a wrapper that enlarges the domain whenever
  the fire approaches a boundary: front heaps and tile pools are not
  copied; only the small tile-index grid is re-anchored and the 2D fields
  are padded.
- **`checkpoint()` + `from_checkpoint(...)`** — same re-anchoring, but
  through a persistent snapshot. Use it when growth coincides with a
  save/restore boundary (e.g. moving the run to another process).

Both enforce the same rules (see below). A typical in-place growth loop:

```python
try:
    sim.step(seconds=3600)
except PropagatorOutOfBoundsError:
    margin = 8 * TILE_SIZE          # grow generously so growth is rare
    new_origin = (sim.origin[0] - margin, sim.origin[1] - margin)
    new_shape = (sim.veg.shape[0] + 2 * margin, sim.veg.shape[1] + 2 * margin)
    new_veg, new_dem = load_window(new_origin, new_shape)   # your loader
    sim.expand(new_veg, new_dem, new_origin)
    sim.step(seconds=3600)          # fire continues across the old boundary
```

With the default `out_of_bounds_mode="raise"`, the propagation kernel
*suspends* a realization just before it would ignite a cell on the boundary
ring, leaving its event heap intact, and `step()` raises
`PropagatorOutOfBoundsError`. Nothing is lost: checkpoint, rebuild on a
larger grid, and resume.

```python
import numpy as np
from propagator.core import Propagator, PropagatorOutOfBoundsError
from propagator.core import TILE_SIZE

sim = Propagator(veg=veg, dem=dem, origin=(4096, 4096), realizations=100)
...

try:
    sim.step(seconds=3600)
except PropagatorOutOfBoundsError:
    cp = sim.checkpoint()

    # grow by one tile (32 cells) on every side; the wrapper loads the
    # larger rasters, e.g. from a cloud-optimized GeoTIFF
    margin = TILE_SIZE
    new_origin = (cp.origin[0] - margin, cp.origin[1] - margin)
    new_shape = (cp.shape[0] + 2 * margin, cp.shape[1] + 2 * margin)
    new_veg, new_dem = load_window(new_origin, new_shape)  # your loader

    sim = Propagator.from_checkpoint(
        cp, veg=new_veg, dem=new_dem, origin=new_origin
    )
    sim.step(seconds=3600)  # fire continues across the old boundary
```

Rules enforced by `from_checkpoint`:

- The new grid must fully contain the checkpointed grid (the origin can
  only move north/west, never south/east).
- North/west growth — `checkpoint.origin - origin` — must be a multiple of
  the tile size (`TILE_SIZE`, 32 cells). This lets the block-sparse tile
  pools transfer byte-for-byte; only the small tile-index grid is
  re-anchored. Growth to the south/east has no alignment constraint.
- `realizations`, `cellsize` and `do_spotting` must match the checkpoint.

During growth:

- Vegetation in the overlap region is taken from the checkpoint, so past
  `vegetation_changes` survive; outside it, the caller-provided rasters
  are used.
- Weather fields (`moisture`, `wind_dir`, `wind_speed`) are padded by edge
  replication until fresh boundary conditions are set; action moisture is
  padded with zeros; pending scheduler events are shifted and padded
  automatically.

### `SimulationRunner` and COG-backed growth

`propagator.core.runner.SimulationRunner` wraps the "step, catch
`PropagatorOutOfBoundsError`, expand, retry" loop above and drives it
automatically from a `propagator.io.loader.cog.PropagatorDataFromCogs`
loader (`cog_loader=...`), which is what `--mode cog` in the CLI uses.
`SimulationRunner(grow_margin=...)` validates
`grow_margin % TILE_SIZE == 0` itself in `__post_init__` — the same rule
`expand()` enforces on the growth shift — so misconfiguration fails
immediately instead of surfacing as a core-level error mid-run.

`PropagatorDataFromCogs`'s initial window can be given three ways: the
default `mid_lon`/`mid_lat` + `grid_dim` square; an explicit
`initial_bounds` box (`(minx, miny, maxx, maxy)` in any
`initial_bounds_epsg`), reprojected and snapped outward to whole pixels
on the selected COG's own grid; or an explicit `initial_pixel_origin` +
`initial_pixel_shape` window already expressed in that pixel grid, used
verbatim. The latter two let a caller that already works with a
bounding box (e.g. a REST API request) or a pre-computed pixel window
(e.g. a browser/WASM client) construct the loader directly:

```python
from propagator.io.loader.cog import PropagatorDataFromCogs

loader = PropagatorDataFromCogs(
    dem_urls=dem_urls,
    fuel_urls=fuel_urls,
    initial_bounds=(minx, miny, maxx, maxy),  # your window_bounds
    initial_bounds_epsg=32632,                # your EPSG
)
```

## Freezing inactive tiles to disk

On long runs the burned interior keeps growing while the fire only ever
works at the front. With a `freeze_dir`, burned-out tiles can be paged
to disk so the in-memory working set stays proportional to the active
front — without discarding the per-cell tracking of the interior:

```python
sim = Propagator(veg=veg, dem=dem, realizations=100,
                 freeze_dir="/fast-ssd/run-042")

while simulating:
    sim.step(seconds=3600)
    output = sim.get_output()        # frozen tiles are merged in
    sim.freeze_inactive_tiles()      # e.g. once per output interval
```

A tile is frozen (per realization) only when propagation can provably
never touch it again:

- every in-domain cell is burnt or fuel-free, or
- (spotting disabled) the only remaining unburnt fuel cells are *dead
  holes* — cells whose entire neighbourhood is burnt or fuel-free — and
  no pending front event targets the tile.

Under this criterion freezing is exact: the kernels treat frozen tiles
as fully burnt, which is indistinguishable from reading the real data,
so the dynamics and the RNG stream are unchanged — a seeded run
produces bitwise-identical results with or without freezing.

Everything stays transparent:

- `get_output()` and the dense getters (`get_fire()`,
  `get_arrival_time()`, ...) merge frozen tiles back in automatically.
- Igniting inside a frozen area (via boundary conditions) thaws the
  affected tile; vegetation changes thaw everything, since new fuel can
  invalidate the freeze criterion.
- `checkpoint()` is **incremental**: it records references into the
  store instead of thawing, so snapshotting a run with a huge frozen
  interior costs neither RAM nor tile I/O. Records are append-only
  within a session, so the references stay valid across thaw/refreeze
  churn and repeated restores.
- `expand()` keeps frozen tiles valid — store keys are world-anchored.

### Fuzzy freezing (Rust core only)

With spotting enabled the exact criterion is strict (every fuel cell
burnt), so many burned-out-looking tiles stay in memory. The Rust core
can additionally freeze *cold* tiles chosen by a heuristic:

```python
from propagator.rust_core import Propagator as RustPropagator

sim = RustPropagator(..., freeze_dir="/fast-ssd/run-042",
                     fuzzy_freeze_threshold=0.9,  # >= 90 % burnt/fuel-free
                     fuzzy_freeze_margin=1)       # no front event within 1 tile
print(sim.freeze_stats())  # dead_tiles, cold_tiles, fault_ins, fault_in_bytes
```

or `--core rust --freeze_dir DIR --fuzzy_freeze_threshold 0.9
[--fuzzy_freeze_margin 1]` on the CLI. A cold tile is never treated as
burnt: as soon as the fire (or an ember) touches it, the kernel loads it
back from the store ("fault-in") and continues with the real data. The
threshold is therefore a pure memory/I-O trade-off and seeded runs stay
bitwise identical. Lower thresholds free more memory at the price of
more fault-ins. The option requires `freeze_dir`; the numba core does
not support it.

### Edge-cache trimming (Rust core only)

The Rust core caches the realization-independent spread quantities of
every cell edge (probability, transition time, RoS, intensity) in 32×32
blocks of ~168 KB, shared by all realizations. A block is only read when
one of its cells burns, so blocks far from every front are dead weight.
After each output the runner calls `trim_edge_cache(margin)`, which frees
the blocks with no pending front event within `margin` tiles in any
realization; a freed block is recomputed with identical values if fire
comes back, so results stay bitwise identical. It needs no `freeze_dir`.
The margin is `--edge_cache_trim_margin` (default `1`; `null` disables).

Frozen tiles are 13 KB each in an append-only fixed-record file
(`frozen_tiles.bin`). The store is session-scoped: `save()` copies the
records a checkpoint references into a sidecar file (see below), so
persisted checkpoints never depend on the session store.

### Output aggregation cache

Rendering outputs does **not** re-read frozen tiles from disk. When a
tile is frozen, its contribution to the output aggregates (burn counts,
spotting counts, arrival min/sum, RoS and intensity sum/max) is folded
into an in-memory cache — one block per spatial tile position,
aggregated across all realizations (~72 bytes per frozen cell, i.e.
~72 KB per 32×32 position). `get_output()` then adds these cached
blocks to the live-tile fold, so hourly outputs on a run with a huge
frozen interior cost no tile I/O at all.

The cache maintains itself:

- **Freeze** adds the new record's contribution to its position's block.
- **Thaw** marks the position dirty (min/max aggregates cannot be
  subtracted); the next fold rebuilds just that position from the
  remaining frozen records.
- **Restore** invalidates the cache; the next fold rebuilds it in one
  pass over the store — the same cost a single uncached output used to
  pay on every call.

One subtlety: the cache accumulates floating-point sums in a different
order than a from-scratch fold, so the *mean* output fields
(`mean_arrival_time`, `ros_mean`, `fli_mean`, `flame_height_mean`,
`radiant_reach_mean`) can differ from an
uncached computation in the last bits of floating-point precision.
Counts, probabilities, minima and maxima are exact.

## Checkpoint format

`save()` writes a compressed NumPy `.npz` archive with a `version` field.
All state arrays are stored natively; the pending boundary-condition queue
is embedded as a pickled blob. Checkpoints written by a newer format
version are rejected on load.

If the checkpoint references frozen tiles, `save()` streams their records
(memory-bounded) into a sidecar file next to the archive —
`run-042.npz` + `run-042.tiles` — and the two files must be kept
together. On resume, `from_checkpoint(..., freeze_dir=...)` imports the
records into the new session's store (they stay frozen); without a
`freeze_dir` they are materialized into memory instead.
