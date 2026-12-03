"""Batched, parallel sweeps over a Cartesian product of parameter axes.

[`GridSweep`][jbubble.utils.gridsweep.GridSweep] has two public entry
points:

- [`run`][jbubble.utils.gridsweep.GridSweep.run] runs the full sweep and
  returns a grid-shaped PyTree of NumPy arrays with leaves of shape
  `(*grid_shape, *leaf_shape)`.
- [`batches`][jbubble.utils.gridsweep.GridSweep.batches] is a lazy
  iterator that yields `(params, outputs)` one batch at a time, so memory
  stays O(`batch_size`).

You decide what to do with each batch: stream it to disk, accumulate
statistics, track a running argmin, or build a dataset.

Notes
-----
- `GridSweep` traces `fn` once, compiles one chunk program ahead of time
  for each device it uses, and evaluates fixed-size chunks of the grid
  concurrently from a pool of worker threads. By default, on CPU, a chunk
  evaluates its points one after another with `jax.lax.map`; on GPU or
  TPU, it evaluates them as one batch with `jax.vmap`. Up to 31 workers
  share the default CPU device, so you don't set `JAX_NUM_CPU_DEVICES` or
  `XLA_FLAGS` to run in parallel.
- Values of parameters that you don't sweep can be traced arguments,
  `fixed`, so a rerun with new values compiles nothing.
- `fn` must be JAX-compatible: `GridSweep` calls it through `jax.jit` and
  `jax.lax.map` or `jax.vmap`.
- Results come back to the host as NumPy arrays, in grid order.
- Grid order is row-major (the last axis varies fastest), matching the
  `numpy.unravel_index` conventions.

Examples
--------
```python
import jax.numpy as jnp

from jbubble import run_simulation
from jbubble.utils import GridSweep
from jbubble.utils.presets import free_bubble


def peak_ratio(R0, pressure, freq):
    eom, pulse = free_bubble(R0=R0, freq=freq, pressure=pressure)
    return run_simulation(eom, pulse).radius.max() / R0


radii = jnp.linspace(1e-6, 5e-6, 20)
pressures = jnp.array([50e3, 100e3, 200e3])
space = {"R0": radii, "pressure": pressures}
gs = GridSweep(peak_ratio, space, fixed={"freq": 1e6})

# full sweep: grid-shaped PyTree of NumPy arrays
grid = gs.run()  # shape (20, 3)

# the same sweep at 2 MHz, without compiling again
grid_2MHz = gs.run(fixed={"freq": 2e6})

# or stream batch by batch
for params, outputs in gs.batches():
    process(params, outputs)
```
"""

from __future__ import annotations

import math
import operator
import os
import queue
import warnings
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import make_single_device_sharding
from tqdm import TqdmWarning

# In a Jupyter kernel without ipywidgets, importing tqdm.auto warns that
# IProgress isn't found and falls back to a text bar. The text bar works, so
# don't tell every notebook that imports jbubble.utils to install ipywidgets.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", TqdmWarning)
    from tqdm.auto import tqdm

PyTree = Any

__all__ = ["GridSweep"]

# Prefix of the worker thread names, so you can tell them apart in a debugger
# or a thread dump.
_THREAD_NAME_PREFIX = "jbubble-gridsweep"

# XLA's CPU client runs at most 32 computations at a time on each CPU device
# (`max_inflight_computations_per_device = 32` in openxla/xla
# xla/pjrt/plugin/xla_cpu/cpu_client_options.h), and JAX has no option to
# change it. Further computations wait for a free slot. A host callback inside
# `fn` that runs a JAX operation needs a slot of its own, so if all 32 slots
# belonged to chunks waiting in such a callback, the sweep would deadlock.
# Running at most 31 chunks per CPU device leaves one slot free; more than 32
# would add no parallelism anyway.
_MAX_CHUNKS_PER_CPU_DEVICE = 31

# Values of the `batching` argument.
_BATCHING_MODES = ("auto", "map", "vmap")


def _available_cores() -> int:
    """Return the number of CPU cores that this process may run on."""
    # Python 3.13+: honours the CPU affinity mask and PYTHON_CPU_COUNT.
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        n = process_cpu_count()
        if n:
            return int(n)
    # Python 3.12 on Linux: the CPU affinity mask.
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        try:
            n = len(sched_getaffinity(0))
        except OSError:
            n = 0
        if n:
            return n
    return os.cpu_count() or 1


def _resolve_devices(devices: int | Sequence[jax.Device] | None) -> list[jax.Device]:
    """Turn the `devices` argument into a list of distinct JAX devices.

    `None` gives every local device. On CPU, `_resolve_devices_and_workers`
    then keeps only as many as the workers need.
    """
    local = jax.local_devices()
    if devices is None:
        return list(local)
    if isinstance(devices, bool):
        raise TypeError("devices must be None, an int, or a sequence of devices.")
    if isinstance(devices, int | np.integer):
        n = int(devices)
        if not 1 <= n <= len(local):
            raise ValueError(
                f"devices={n}, but {len(local)} local {local[0].platform} "
                "device(s) are available. On CPU, set `workers` instead: worker "
                "threads run in parallel on a single CPU device."
            )
        return list(local[:n])
    resolved = list(devices)
    if not resolved:
        raise ValueError("devices must not be an empty sequence.")
    if not all(isinstance(d, jax.Device) for d in resolved):
        raise TypeError("devices must contain only jax.Device objects.")
    if len(set(resolved)) != len(resolved):
        raise ValueError("devices must not contain the same device twice.")
    return resolved


def _resolve_devices_and_workers(
    devices: int | Sequence[jax.Device] | None, workers: int | None
) -> tuple[list[jax.Device], int]:
    """Turn the `devices` and `workers` arguments into a device list and a count.

    On CPU, at most `_MAX_CHUNKS_PER_CPU_DEVICE` workers share each device.
    An explicit `workers` above that limit is lowered to it, with a warning.
    """
    local = jax.local_devices()
    # Extra virtual CPU devices share the same cores, so on CPU `devices=None`
    # uses only as many devices as the workers need, one per
    # _MAX_CHUNKS_PER_CPU_DEVICE workers, which is one device on most
    # machines. Each device costs a compile. Each accelerator brings its own
    # hardware, so `devices=None` uses all of them.
    auto_cpu = devices is None and local[0].platform == "cpu"
    resolved = _resolve_devices(devices)
    limit = (
        _MAX_CHUNKS_PER_CPU_DEVICE * len(resolved)
        if any(d.platform == "cpu" for d in resolved)
        else None
    )

    if workers is None:
        if all(d.platform == "cpu" for d in resolved):
            workers = min(
                _available_cores(), _MAX_CHUNKS_PER_CPU_DEVICE * len(resolved)
            )
            if not auto_cpu:
                workers = max(workers, len(resolved))
        else:
            workers = len(resolved)
    else:
        workers = operator.index(workers)
        if workers < 1:
            raise ValueError(f"workers must be at least 1, got {workers}.")
        if limit is not None and workers > limit:
            needed = math.ceil(workers / _MAX_CHUNKS_PER_CPU_DEVICE)
            if auto_cpu:
                how = f"set `JAX_NUM_CPU_DEVICES={needed}` before you import JAX"
            elif len(jax.local_devices(backend="cpu")) >= needed:
                how = f"pass `devices={needed}`"
            else:
                how = (
                    f"set `JAX_NUM_CPU_DEVICES={needed}` before you import JAX "
                    f"and pass `devices={needed}`"
                )
            warnings.warn(
                f"workers={workers}, but {len(resolved)} CPU device(s) can run "
                f"at most {limit} chunks at a time without risking a deadlock, "
                f"so GridSweep uses {limit} workers. XLA runs at most 32 "
                "computations at a time on each CPU device. To run "
                f"{workers} workers, {how}.",
                stacklevel=3,
            )
            workers = limit

    if auto_cpu:
        resolved = resolved[: math.ceil(workers / _MAX_CHUNKS_PER_CPU_DEVICE)]
    elif workers < len(resolved):
        raise ValueError(
            f"workers={workers}, but the sweep uses {len(resolved)} "
            "devices: each device needs at least one worker."
        )
    return resolved, workers


def _resolve_batching(batching: str, devices: Sequence[jax.Device]) -> str:
    """Turn the `batching` argument into `"map"` or `"vmap"`.

    `"auto"` gives `"map"` when every device is a CPU. There, with an
    explicit solver, XLA compiles each loop of a `jax.lax.map` chunk into one
    kernel, and those chunks usually outrun `jax.vmap` chunks: under
    `jax.vmap`, the samples that a solve saves inside its loop become batched
    scatters, and XLA's CPU backend doesn't compile a loop that contains a
    scatter into one kernel. `"auto"` doesn't inspect `fn`, so it also gives
    `"map"` for an implicit solver, whose loops call LAPACK and so never
    compile into one kernel; the class docstring tells you to pass `"vmap"`
    there. On a GPU or TPU, `"map"` would evaluate one point at a time, so
    `"auto"` keeps `"vmap"`.
    """
    if batching not in _BATCHING_MODES:
        raise ValueError(
            f"batching must be 'auto', 'map', or 'vmap', got {batching!r}."
        )
    if batching == "auto":
        return "map" if all(d.platform == "cpu" for d in devices) else "vmap"
    return batching


def _fixed_leaf(where: str, leaf: Any) -> np.ndarray:
    """Return a private NumPy copy of one leaf of a fixed value.

    The copy has the dtype that JAX would give the leaf, so a run can't see
    later changes to the caller's array. `where` names the leaf in error
    messages, such as `fixed['medium'].mu.val`.
    """
    array = np.asarray(leaf)
    if not (
        jnp.issubdtype(array.dtype, jnp.number)
        or jnp.issubdtype(array.dtype, jnp.bool_)
    ):
        raise TypeError(
            f"{where} must be a number or an array of numbers, got "
            f"{type(leaf).__name__}. GridSweep passes fixed values to fn as "
            "traced arguments; to pass anything else, close over it in fn."
        )
    return np.array(array, dtype=jax.dtypes.canonicalize_dtype(array.dtype))


def _fixed_default(name: str, value: PyTree) -> PyTree:
    """Return the default value of fixed parameter `name`, with read-only leaves."""
    leaves, treedef = jax.tree_util.tree_flatten_with_path(value)
    arrays = []
    for path, leaf in leaves:
        array = _fixed_leaf(f"fixed[{name!r}]{jax.tree_util.keystr(path)}", leaf)
        array.flags.writeable = False
        arrays.append(array)
    return jax.tree.unflatten(treedef, arrays)


def _fixed_like(name: str, value: PyTree, default: PyTree) -> PyTree:
    """Convert a new value of fixed parameter `name` to match its default.

    The compiled program takes the PyTree structure, shapes, and dtypes of
    the default, so a value that matches them doesn't compile again. If the
    default is a single number or array, any array-like value, such as a
    list, stands for one array.
    """
    default_leaves, default_treedef = jax.tree.flatten(default)
    if jax.tree_util.treedef_is_leaf(default_treedef):
        leaves, treedef = [((), value)], default_treedef
    else:
        leaves, treedef = jax.tree_util.tree_flatten_with_path(value)
    if treedef != default_treedef:
        raise ValueError(
            f"fixed[{name!r}] must keep the PyTree structure that GridSweep "
            f"compiled, {default_treedef}, but got {treedef}. To change it, "
            "create a new GridSweep."
        )
    arrays = []
    for (path, leaf), compiled in zip(leaves, default_leaves, strict=True):
        where = f"fixed[{name!r}]{jax.tree_util.keystr(path)}"
        array = _fixed_leaf(where, leaf)
        if array.shape != compiled.shape:
            raise ValueError(
                f"{where} must keep the shape that GridSweep compiled, "
                f"{compiled.shape}, but got {array.shape}. To change it, "
                "create a new GridSweep."
            )
        if array.dtype != compiled.dtype:
            if not np.can_cast(array.dtype, compiled.dtype, casting="same_kind"):
                raise TypeError(
                    f"{where} has dtype {array.dtype}, which can't be cast to "
                    f"{compiled.dtype}, the dtype that GridSweep compiled, "
                    "without changing its kind. To pass values of another "
                    "kind, give the default that kind when you create the "
                    "GridSweep, such as 1.0 instead of 1 for a float."
                )
            array = array.astype(compiled.dtype)
        arrays.append(array)
    return jax.tree.unflatten(treedef, arrays)


class GridSweep:
    """Batched, parallel sweep over a Cartesian product of named parameter axes.

    `GridSweep` splits the grid into chunks of `per_worker` consecutive
    points, in grid order, and evaluates `fn` at every point of a chunk in
    one compiled call: by default, one point after another with
    `jax.lax.map` on CPU, or as one batch with `jax.vmap` on GPU or TPU.
    It traces `fn` once, compiles one executable per device ahead of time,
    and runs the chunks concurrently from `workers` threads. Parameters
    that you don't sweep can be `fixed`: traced arguments that keep their
    value at every grid point, and that you can change between runs
    without compiling again. Results come back to the host as NumPy
    arrays, in grid order.

    Parameters
    ----------
    fn : callable
        `fn(**params, **fixed) -> PyTree`. `GridSweep` calls it with
        scalar keyword arguments, one per axis name, and with the fixed
        values, so it must be traceable: `GridSweep` calls it through
        `jax.jit` and `jax.lax.map` or `jax.vmap`.
    search_space : dict[str, jax.Array]
        `{param_name: 1-D array of values}`. The sweep covers the
        Cartesian product of all axes, in `sorted()` order of the names
        (Unicode code-point order, so uppercase names sort before lowercase
        ones).
    batch_size : int
        Target number of grid points in each batch that
        [`batches`][jbubble.utils.gridsweep.GridSweep.batches] yields. A
        batch holds one chunk per worker, and each worker evaluates
        `ceil(min(batch_size, total_points) / workers)` points per call.
        The batch size that `GridSweep` uses, in the `batch_size`
        attribute, is therefore at least `min(batch_size, total_points)`
        and less than that plus `workers`, and a grid with at most
        `batch_size` points comes in one batch. Default: `512`.
    progress : bool
        Whether to show a `tqdm` progress bar during iteration.
        Default: `True`.
    devices : int or sequence of jax.Device, optional
        Devices to run on. `None` uses every local device on GPU or TPU. On
        CPU, it uses one local CPU device per 31 workers: the default CPU
        device for up to 31 workers, and more only if you set
        `JAX_NUM_CPU_DEVICES`. An `int` `n` uses the first `n` local
        devices, and a sequence uses exactly those devices.
        Default: `None`.
    workers : int, optional
        Number of chunks evaluated at the same time, each from its own
        thread. `None` uses one worker per CPU core available to the
        process (respecting its CPU affinity), up to 31 per CPU device, on
        CPU, and one worker per device on GPU or TPU. `1` evaluates the
        chunks one after another on the calling thread. `workers` must be
        at least the number of devices. On CPU, `GridSweep` lowers a value
        above 31 per device to that limit; see the parallelism note. The
        default follows the core count, so it also sets `per_worker`; see
        the reproducibility note. Default: `None`.
    fixed : dict[str, PyTree], optional
        Default values of parameters that you don't sweep,
        `{param_name: value}`. `GridSweep` passes each one to `fn` as a
        keyword argument, with the same value at every grid point. A value
        is a PyTree of numbers and arrays, such as a float, an array, or an
        Equinox module, and the compiled program takes it as a traced
        argument, so [`run`][jbubble.utils.gridsweep.GridSweep.run] and
        [`batches`][jbubble.utils.gridsweep.GridSweep.batches] can change
        it without compiling again. A name can't be both swept and fixed.
        Default: no fixed parameters.
    batching : {"auto", "map", "vmap"}
        How each chunk evaluates its points. `"map"` evaluates them one
        after another with `jax.lax.map`, and `"vmap"` evaluates them as
        one batch with `jax.vmap`; see the batching note. `"auto"` uses
        `"map"` when every device is a CPU and `"vmap"` otherwise. To sweep
        with an implicit solver on CPU, such as the `Kvaerno5` of
        [`SolverConfig.stiff`][jbubble.solver.SolverConfig.stiff], pass
        `"vmap"`, which is faster there; see the speed notes.
        Default: `"auto"`.

    Attributes
    ----------
    devices : list[jax.Device]
        Devices that the sweep runs on. A grid with fewer chunks than
        devices uses only as many devices as it has chunks.
    workers : int
        Number of chunks evaluated at the same time. It's at most the
        number of chunks in the grid.
    per_worker : int
        Number of grid points in each chunk, that is, in each call of the
        compiled program.
    batch_size : int
        Number of grid points in each batch: `per_worker * workers`.
    batching : str
        How each chunk evaluates its points, `"map"` or `"vmap"`, with
        `"auto"` resolved.

    Raises
    ------
    ValueError
        If `search_space` is empty or one of its axes isn't a non-empty
        1-D array, if a name is in both `search_space` and `fixed`, if
        `batch_size` or `workers` is less than 1, if `devices` asks for
        more devices than are available or repeats a device, if `workers`
        is less than the number of devices, or if `batching` isn't
        `"auto"`, `"map"`, or `"vmap"`.
    TypeError
        If `fn` isn't callable, a name in `search_space` or `fixed` isn't
        a string, `fixed` isn't a mapping, a fixed value has a leaf that
        isn't a number or an array, `batch_size` or `workers` isn't an
        integer, or `devices` has the wrong type.

    Warns
    -----
    UserWarning
        If `workers` is more than 31 per CPU device. `GridSweep` then runs
        31 workers per CPU device.

    Notes
    -----
    - **Parallelism.** On CPU, one JAX device runs computations from
      several threads in parallel, so up to 31 workers need no
      `JAX_NUM_CPU_DEVICES` or `XLA_FLAGS` setup. XLA runs at most 32
      computations at a time on each CPU device, and a host callback that
      runs a JAX operation needs a free slot, so `GridSweep` runs at most
      31 chunks at a time on each CPU device. To use more than 31 cores,
      set `JAX_NUM_CPU_DEVICES` to `ceil(cores / 31)` before you import
      JAX; `devices=None` then uses as many CPU devices as the workers
      need. Below 32 workers, extra virtual CPU devices only add compiles.
      To leave cores free on a shared machine, or in a container whose CPU
      quota Python can't see, set `workers`.
    - **Batching.** In `"map"` mode, a chunk evaluates its points one
      after another inside one compiled loop. It costs the sum of its
      points' costs, and each point gives the same bits as a single call,
      `jax.jit(fn)(**point, **fixed)`, whatever the chunk size. XLA
      doesn't promise this bitwise agreement, but jbubble's tests check
      it. In `"vmap"` mode, a chunk evaluates its points as one batch. An
      adaptive solver then steps the whole batch in lockstep, until its
      slowest point finishes, and the batched program rounds differently
      from a single call, so results differ from single solves by
      rounding, which can grow past the solver tolerances near violent
      collapses. On a GPU or TPU, `"auto"` uses `"vmap"`, because `"map"`
      would evaluate one point at a time. jbubble's performance on GPUs
      isn't characterised yet.
    - **Speed on CPU with an explicit solver.** With an explicit solver,
      such as the default `Dopri5`, jaxlib 0.12 and later compile each
      loop of a `"map"` chunk into one kernel. Under `jax.vmap`, the
      samples that a solve saves inside its loop become batched scatters,
      and XLA doesn't compile a loop that contains a scatter into one
      kernel. So `"map"` chunks usually outrun `"vmap"` chunks, most of
      all when each solve saves many samples, such as the 1024 of the
      default [`SaveSpec`][jbubble.solver.SaveSpec], and when the points
      take different numbers of steps. When every point saves a few
      samples and takes about the same number of steps, `"vmap"` chunks
      can be faster: 1.4 to 1.8 times as fast on a near-uniform grid that
      saves two samples per solve, in provisional measurements on an
      Apple M4 Max.
    - **Speed on CPU with an implicit solver.** An implicit solver, such
      as the `Kvaerno5` of
      [`SolverConfig.stiff`][jbubble.solver.SolverConfig.stiff], solves
      linear systems with LAPACK at every step, and XLA doesn't compile a
      loop that calls LAPACK into one kernel, in either mode. Each step
      then runs as many small kernels, each dispatched separately: a
      `"map"` chunk dispatches them once for each point, and a `"vmap"`
      chunk once for all of its points. So to sweep with an implicit
      solver, pass `batching="vmap"`. In provisional measurements on an
      Apple M4 Max, `"map"` chunks of `Kvaerno5` solves reached only about
      0.5 to 0.7 times the throughput of `"vmap"` chunks.
    - **Fixed parameters.** A fixed value is an argument of the compiled
      program, so a run with a new value reuses the program and costs only
      the evaluations. If `fn` closes over a value instead, the value is a
      constant of the program, and a new value needs a new `GridSweep`,
      which traces and compiles `fn` again. XLA can fold a constant into
      the program, so a closed-over value and the same value passed
      through `fixed` can round differently. Near violent collapses, the
      saved trajectories can then differ by more than the solver
      tolerances, in either mode.
    - **Compilation.** Every call has the same shapes, `per_worker` points
      and the fixed shapes, so `fn` is traced once and compiled once per
      device: neither a ragged last chunk nor new fixed values trigger a
      recompile. `GridSweep` pads the ragged chunk with copies of its last
      grid point, never with synthetic values such as zeros, and drops the
      padding from the output. In `"map"` mode, each copy costs as much as
      a real point.
    - **Load balancing.** Up to `2 * workers` chunks are in flight at a
      time, across batch boundaries, so a slow chunk holds up only its own
      worker. In `"vmap"` mode, a point that hits `max_steps` slows its
      whole chunk; in `"map"` mode, it costs only its own steps. Check
      `converged` in the results. A `"map"` chunk takes as long as all of
      its points together, so smaller chunks balance the load better
      across workers; to get them, lower `batch_size`, which doesn't
      change `"map"` results.
    - **Reproducibility.** In `"map"` mode, results don't depend on
      `per_worker`, `workers`, or `devices`. In `"vmap"` mode, for a given
      `per_worker`, results don't depend on `workers` or `devices`: a
      sweep is bitwise identical to a serial sweep (`workers=1`) with the
      same `per_worker`. `per_worker` is
      `ceil(min(batch_size, total_points) / workers)`, so by default it
      depends on the core count and the grid size. A different chunk size
      compiles a different `"vmap"` program, which can shift saved
      trajectories near violent collapses by more than the solver
      tolerances. To get the same `"vmap"` chunks on another machine,
      pass `workers` and `batch_size` explicitly. `"auto"` follows the
      device platform, so to get the same results on a CPU and a GPU,
      pass `batching` too. A different CPU or JAX version can still
      change the results slightly.
    - **Stopping early.** If you stop iterating over
      [`batches`][jbubble.utils.gridsweep.GridSweep.batches] early, for
      example with `break`, an exception, or Ctrl+C, `GridSweep` cancels
      the chunks that haven't started and waits for the running ones to
      finish.
    - **Memory.** Device memory holds at most `workers` chunks at a time,
      and host memory holds at most `2 * workers` finished chunks plus the
      current batch. A `"map"` chunk needs the working memory of one point
      at a time, such as the checkpoints of a reverse-mode gradient, and a
      `"vmap"` chunk needs it for all of its points at once.
    - **Thread safety.** Host callbacks inside `fn`, such as
      `jax.debug.callback` or `jax.debug.print`, can run at the same time
      from several threads, so they must be thread-safe. A host callback
      must not run JAX operations, such as comparing or reducing the
      `jax.Array` arguments of a `jax.debug.callback`; convert them with
      `np.asarray` first. Such an operation needs a free computation slot
      on the device, so it's slow, and it can deadlock if other JAX
      computations in the process fill the slots. Worker threads don't
      inherit JAX settings that a `with` block sets for the calling thread
      only, such as `jax.enable_x64(...)` or `jax.debug_nans(...)`, so
      with more than one worker, the chunks run without them. Set them
      with `jax.config.update` instead.
    - **Known issue.** From JAX 0.11.1, XLA on CPU can deadlock when at
      least as many large FFTs inside a loop run at the same time as XLA
      has threads in its pool
      ([jax-ml/jax#41265](https://github.com/jax-ml/jax/issues/41265)),
      and chunks that run at the same time add to that count. If `fn` runs
      FFTs inside the ODE solve and the sweep stops making progress, set
      `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false` before you import
      JAX, as the issue suggests; each FFT then runs on one thread. To
      keep FFTs multithreaded, use the issue's other workaround: before
      you import JAX, set `PJRT_NPROC` to more than the number of FFTs in
      flight, which gives the pool more threads. Fewer `workers` also
      means fewer FFTs in flight, but that doesn't help when a single
      chunk runs enough FFTs at the same time.

    Examples
    --------
    Sweep the peak expansion ratio of a free bubble over radius and
    pressure on every available core:

    ```python
    import jax.numpy as jnp

    from jbubble import run_simulation
    from jbubble.utils.gridsweep import GridSweep
    from jbubble.utils.presets import free_bubble


    def peak_ratio(R0, pressure):
        eom, pulse = free_bubble(R0=R0, pressure=pressure)
        result = run_simulation(eom, pulse)
        return {"ratio": result.radius.max() / R0, "ok": result.converged}


    search_space = {
        "R0": jnp.linspace(1e-6, 5e-6, 20),
        "pressure": jnp.array([50e3, 200e3]),
    }
    grid = GridSweep(peak_ratio, search_space).run()
    print(grid["ratio"].shape)  # (20, 2), a NumPy array
    print(grid["ok"].all())  # True if every simulation converged
    ```

    To leave cores free on a shared machine, limit the worker count:

    ```python
    grid = GridSweep(peak_ratio, search_space, workers=4).run()
    ```

    To rerun the sweep at another frequency without compiling again, make
    the frequency a fixed parameter:

    ```python
    def peak_ratio_at(R0, pressure, freq):
        eom, pulse = free_bubble(R0=R0, freq=freq, pressure=pressure)
        return run_simulation(eom, pulse).radius.max() / R0


    sweep = GridSweep(peak_ratio_at, search_space, fixed={"freq": 1e6})
    at_1MHz = sweep.run()
    at_2MHz = sweep.run(fixed={"freq": 2e6})  # same compiled program
    ```
    """

    def __init__(
        self,
        fn: Callable[..., PyTree],
        search_space: Mapping[str, Any],
        batch_size: int = 512,
        progress: bool = True,
        devices: int | Sequence[jax.Device] | None = None,
        workers: int | None = None,
        *,
        fixed: Mapping[str, PyTree] | None = None,
        batching: Literal["auto", "map", "vmap"] = "auto",
    ) -> None:
        if not callable(fn):
            raise TypeError(f"fn must be callable, got {type(fn).__name__}.")
        if not search_space:
            raise ValueError("search_space must have at least one axis.")
        if not all(isinstance(k, str) for k in search_space):
            raise TypeError("search_space names must be strings.")
        if fixed is None:
            fixed = {}
        elif not isinstance(fixed, Mapping):
            raise TypeError(
                f"fixed must be a mapping of names to values, got "
                f"{type(fixed).__name__}."
            )
        if not all(isinstance(k, str) for k in fixed):
            raise TypeError("fixed names must be strings.")
        swept_and_fixed = sorted(set(search_space) & set(fixed))
        if swept_and_fixed:
            raise ValueError(
                f"{swept_and_fixed} appear in both search_space and fixed: a "
                "parameter is either swept or fixed."
            )
        batch_size = operator.index(batch_size)
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}.")

        self.fn = fn
        self.search_space = search_space
        self.progress = progress

        # Stable ordering so multi-index resolution is deterministic
        self._keys = sorted(search_space)
        self._axes = [jnp.asarray(search_space[k]) for k in self._keys]
        for k, a in zip(self._keys, self._axes, strict=True):
            if a.ndim != 1 or a.shape[0] == 0:
                raise ValueError(
                    f"search_space[{k!r}] must be a non-empty 1-D array, "
                    f"got shape {a.shape}."
                )
        # Host copies: GridSweep gathers each chunk's parameters with NumPy.
        self._host_axes = [np.asarray(a) for a in self._axes]
        self._sizes = [a.shape[0] for a in self._host_axes]
        self._N = math.prod(self._sizes)
        # Host copies with read-only leaves. The `fixed` property hands out
        # new containers around them, so the defaults can't change behind a
        # run.
        self._fixed = {name: _fixed_default(name, v) for name, v in fixed.items()}

        resolved, workers = _resolve_devices_and_workers(devices, workers)
        self.batching = _resolve_batching(batching, resolved)
        self.per_worker = math.ceil(min(batch_size, self._N) / workers)
        self.workers = min(workers, math.ceil(self._N / self.per_worker))
        self.batch_size = self.per_worker * self.workers
        # Don't compile for devices that a small grid leaves idle.
        self.devices = resolved[: self.workers]

        self._jitted = jax.jit(self._evaluate_chunk)
        self._executables: dict[jax.Device, Any] = {}

    @property
    def grid_shape(self) -> tuple[int, ...]:
        """Shape of the full parameter grid, one int per axis."""
        return tuple(self._sizes)

    @property
    def total_points(self) -> int:
        """Total number of grid points."""
        return self._N

    @property
    def num_batches(self) -> int:
        """Number of batches that `batches` yields."""
        return math.ceil(self._N / self.batch_size)

    @property
    def axes(self) -> dict[str, jax.Array]:
        """Parameter axes in sweep order, that is, `sorted()` order of the names."""
        return dict(zip(self._keys, self._axes, strict=True))

    @property
    def fixed(self) -> dict[str, PyTree]:
        """Default values of the fixed parameters, with read-only NumPy leaves.

        [`run`][jbubble.utils.gridsweep.GridSweep.run] and
        [`batches`][jbubble.utils.gridsweep.GridSweep.batches] use them for
        every name that their own `fixed` argument leaves out. Each access
        returns new containers, such as dicts and lists, around the same
        read-only leaves, so changing what it returns doesn't change the
        sweep.
        """
        return {
            name: jax.tree.map(lambda leaf: leaf, value)
            for name, value in self._fixed.items()
        }

    # ── internals ───────────────────────────────────────────────────────────

    def _evaluate_chunk(
        self, params: dict[str, jax.Array], fixed: dict[str, PyTree]
    ) -> PyTree:
        """Evaluate `fn` at every point of a chunk: the compiled program.

        `params` holds one array of `per_worker` values per axis, and
        `fixed` holds the fixed values, which every point shares.
        """

        def point(values: dict[str, jax.Array]) -> PyTree:
            return self.fn(**values, **fixed)

        if self.batching == "map":
            return jax.lax.map(point, params)
        return jax.vmap(point)(params)

    def _fixed_values(self, fixed: Mapping[str, PyTree] | None) -> dict[str, PyTree]:
        """Return the fixed values of one run: the defaults, updated by `fixed`."""
        if fixed is None:
            return self._fixed
        if not isinstance(fixed, Mapping):
            raise TypeError(
                f"fixed must be a mapping of names to values, got "
                f"{type(fixed).__name__}."
            )
        unknown = [name for name in fixed if name not in self._fixed]
        if unknown:
            has = (
                f"fixes only {sorted(self._fixed)}"
                if self._fixed
                else "has no fixed parameters"
            )
            raise ValueError(
                f"fixed names {unknown}, but this GridSweep {has}. To fix "
                "another parameter, pass it in fixed when you create the "
                "GridSweep."
            )
        values = dict(self._fixed)
        for name, value in fixed.items():
            values[name] = _fixed_like(name, value, self._fixed[name])
        return values

    def _gather(self, flat: np.ndarray) -> dict[str, np.ndarray]:
        """Return the parameter values at the given flat grid indices."""
        multi = np.unravel_index(flat, self._sizes)
        return {k: self._host_axes[i][multi[i]] for i, k in enumerate(self._keys)}

    def _compile(self) -> None:
        """Compile the chunk program for each device, one device at a time.

        Every lowering has the same abstract input shapes, so JAX traces
        `fn` only once. Compiling sequentially bounds the peak memory.
        """
        fixed_leaves, fixed_treedef = jax.tree.flatten(self._fixed)
        for device in self.devices:
            if device in self._executables:
                continue
            sharding = make_single_device_sharding(device)
            params = {
                k: jax.ShapeDtypeStruct((self.per_worker,), a.dtype, sharding=sharding)
                for k, a in zip(self._keys, self._host_axes, strict=True)
            }
            fixed = jax.tree.unflatten(
                fixed_treedef,
                [
                    jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding)
                    for x in fixed_leaves
                ],
            )
            self._executables[device] = self._jitted.lower(params, fixed).compile()

    def _chunk_size(self, c: int) -> int:
        """Return the number of real (unpadded) grid points in chunk `c`."""
        return min(self.per_worker, self._N - c * self.per_worker)

    def _run_chunk(self, c: int, device: jax.Device, fixed: PyTree) -> PyTree:
        """Evaluate chunk `c` on `device` and return its outputs on the host.

        `fixed` holds the fixed values of the run, already on `device`.
        """
        start = c * self.per_worker
        n = self._chunk_size(c)
        # Pad a ragged chunk with copies of its last real point: a synthetic
        # value, such as R0 = 0, could hit max_steps and stall the chunk.
        flat = np.minimum(np.arange(start, start + self.per_worker), start + n - 1)
        args = jax.device_put(self._gather(flat), device)
        out = jax.device_get(self._executables[device](args, fixed))
        return jax.tree.map(lambda x: x[:n], out)

    def _chunks(self, fixed: dict[str, PyTree]) -> Generator[PyTree]:
        """Yield the chunk outputs in grid order.

        `fixed` holds the fixed values of the run, on the host. With more
        than one worker, a thread pool keeps up to `2 * workers` chunks in
        flight, across batch boundaries. Closing the generator cancels the
        chunks that haven't started and waits for the running ones.
        """
        n_chunks = math.ceil(self._N / self.per_worker)
        # Copy the fixed values to each device once per run, not per chunk.
        on_device = {d: jax.device_put(fixed, d) for d in self.devices}
        if self.workers == 1:
            device = self.devices[0]
            for c in range(n_chunks):
                yield self._run_chunk(c, device, on_device[device])
            return

        # One token per worker, spread round-robin over the devices. A chunk
        # takes a token for as long as it runs, so no device runs more than
        # its share of the workers at a time.
        tokens: queue.SimpleQueue[jax.Device] = queue.SimpleQueue()
        for i in range(self.workers):
            tokens.put(self.devices[i % len(self.devices)])

        def task(c: int) -> PyTree:
            device = tokens.get()
            try:
                return self._run_chunk(c, device, on_device[device])
            finally:
                tokens.put(device)

        pool = ThreadPoolExecutor(
            max_workers=self.workers, thread_name_prefix=_THREAD_NAME_PREFIX
        )
        window: deque[Future[PyTree]] = deque()
        try:
            submitted = 0
            while submitted < n_chunks or window:
                while submitted < n_chunks and len(window) < 2 * self.workers:
                    window.append(pool.submit(task, submitted))
                    submitted += 1
                yield window.popleft().result()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _progress_chunks(self, fixed: dict[str, PyTree]) -> Generator[PyTree]:
        """Compile, then yield the chunk outputs while updating a progress bar."""
        compiled = all(d in self._executables for d in self.devices)
        desc = "Grid sweep" if compiled else "Grid sweep (compiling)"
        with tqdm(
            total=self._N, desc=desc, unit="pt", disable=not self.progress
        ) as bar:
            if not compiled:
                self._compile()
                bar.set_description_str("Grid sweep")
            chunks = self._chunks(fixed)
            try:
                for c, out in enumerate(chunks):
                    bar.update(self._chunk_size(c))
                    yield out
            finally:
                # Close the inner generator explicitly so the thread pool
                # stops even where garbage collection is lazy.
                chunks.close()

    def _batches(
        self, fixed: dict[str, PyTree]
    ) -> Generator[tuple[dict[str, np.ndarray], PyTree]]:
        """Yield the batches of `batches`, with the given fixed values."""
        buffer: list[PyTree] = []
        start = 0
        chunks = self._progress_chunks(fixed)
        try:
            for out in chunks:
                buffer.append(out)
                end = min(start + self.per_worker * len(buffer), self._N)
                if len(buffer) == self.workers or end == self._N:
                    params = self._gather(np.arange(start, end))
                    outputs = jax.tree.map(lambda *xs: np.concatenate(xs), *buffer)
                    buffer, start = [], end
                    yield params, outputs
        finally:
            chunks.close()

    # ── public API ──────────────────────────────────────────────────────────

    def batches(
        self, *, fixed: Mapping[str, PyTree] | None = None
    ) -> Generator[tuple[dict[str, np.ndarray], PyTree]]:
        """Iterate lazily over the grid, one batch at a time.

        The first iteration compiles `fn`. Batches arrive in grid order;
        each has `batch_size` points except possibly the last.

        Parameters
        ----------
        fixed : dict[str, PyTree], optional
            New values for some or all of the fixed parameters, for this
            iteration only, as in
            [`run`][jbubble.utils.gridsweep.GridSweep.run]. `batches`
            checks them when you call it, before the first batch.
            Default: the values that you passed to the constructor.

        Yields
        ------
        params : dict[str, numpy.ndarray]
            Batch of parameter values: one array per axis name, with one
            value per grid point in the batch. The fixed values aren't
            included.
        outputs : PyTree
            Corresponding outputs of `fn`, as NumPy arrays with a leading
            batch axis.

        Raises
        ------
        ValueError
            If `fixed` names a parameter that the constructor didn't fix,
            or a new value has another PyTree structure or shape.
        TypeError
            If `fixed` isn't a mapping, or a new value has a leaf that isn't
            a number or an array, or whose dtype can't be cast to the
            compiled one within its kind.
        """
        return self._batches(self._fixed_values(fixed))

    def run(self, *, fixed: Mapping[str, PyTree] | None = None) -> PyTree:
        """Run the full sweep and return a grid-shaped PyTree.

        Parameters
        ----------
        fixed : dict[str, PyTree], optional
            New values for some or all of the fixed parameters, for this
            run only. Names that you leave out keep their default values,
            the [`fixed`][jbubble.utils.gridsweep.GridSweep.fixed]
            attribute. A new value needs the PyTree structure and the
            shapes of the default, so the run compiles nothing. `GridSweep`
            casts it to the dtype of the default, such as an `int` to a
            float. Default: the values that you passed to the constructor.

        Returns
        -------
        PyTree
            The structure that `fn` returns, with NumPy-array leaves of
            shape `(*grid_shape, *leaf_shape)`. `grid_shape` follows the axes
            in `search_space` in `sorted()` order of the names (Unicode
            code-point order, so uppercase names sort before lowercase
            ones). The grid is row-major: the last axis varies fastest.

        Raises
        ------
        ValueError
            If `fixed` names a parameter that the constructor didn't fix,
            or a new value has another PyTree structure or shape.
        TypeError
            If `fixed` isn't a mapping, or a new value has a leaf that isn't
            a number or an array, or whose dtype can't be cast to the
            compiled one within its kind, such as a float for an integer.
        """
        values = self._fixed_values(fixed)
        # Fill preallocated arrays chunk by chunk, so the host never holds the
        # result twice.
        grid: list[np.ndarray] = []
        treedef = None
        start = 0
        chunks = self._progress_chunks(values)
        try:
            for c, out in enumerate(chunks):
                leaves, treedef = jax.tree.flatten(out)
                if c == 0:
                    grid = [np.empty((self._N, *x.shape[1:]), x.dtype) for x in leaves]
                end = start + self._chunk_size(c)
                for dst, src in zip(grid, leaves, strict=True):
                    dst[start:end] = src
                start = end
        finally:
            chunks.close()
        shape = self.grid_shape
        return jax.tree.unflatten(
            treedef, [x.reshape(*shape, *x.shape[1:]) for x in grid]
        )
