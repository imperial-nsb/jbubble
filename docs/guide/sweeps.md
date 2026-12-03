# Parameter sweeps

A simulation is a pure JAX function of its parameters, so you can run thousands of them as one batched program. This page shows how to batch simulations with `jax.vmap`, how to sweep a grid of parameters in parallel with [`GridSweep`][jbubble.utils.gridsweep.GridSweep], and how to keep the results correct, reproducible, and on disk.

Every code block on this page runs as written, in order.

## Batch simulations with `jax.vmap`

Write a function of the parameters that you want to vary, then let `jax.vmap` map it over arrays of values. The following code simulates a row of 16 free bubbles from 1 to 5 µm in one call:

```python
import jax
import jax.numpy as jnp

from jbubble import SaveSpec, run_simulation
from jbubble.utils.presets import free_bubble


def peak_ratio(R0):
    eom, pulse = free_bubble(R0=R0, freq=1e6, pressure=100e3)
    result = run_simulation(eom, pulse, save_spec=SaveSpec(256))
    return result.radius.max() / R0, result.converged


radii = jnp.linspace(1e-6, 5e-6, 16)  # [m]
ratios, converged = jax.jit(jax.vmap(peak_ratio))(radii)
print(f"all converged: {bool(converged.all())}")
print(f"largest response: R0 = {radii[ratios.argmax()] * 1e6:.2f} µm")
```

Inside the batch, every simulation takes as many solver steps as the slowest one, so one bubble that collapses violently, or hits `max_steps`, slows the whole batch. Return the `converged` flag with each result: under `jax.vmap`, `run_simulation` can't warn about a failed solve. `jax.lax.map(peak_ratio, radii)` runs the same simulations one after another in one compiled loop instead, so each one takes only its own steps. On a CPU, that's often faster with the default solver, and it's how [`GridSweep`][jbubble.utils.gridsweep.GridSweep] runs on a CPU by default.

## Sweep a grid with `GridSweep`

[`GridSweep`][jbubble.utils.gridsweep.GridSweep] evaluates a function on every point of a Cartesian grid of named parameters. It compiles the function once, splits the grid into chunks, and runs the chunks in parallel on worker threads, one per CPU core by default. By default, on a CPU, a chunk evaluates its points one after another; on a GPU, it evaluates them as one batch; see [Map and vmap chunks](#map-and-vmap-chunks). `GridSweep` returns NumPy arrays shaped like the grid, with one axis per parameter in sorted order of the names.

The function can return any PyTree. Return the metric with the `converged` flag and the step count, so you can mask failed points and spot slow regions of the grid. [`solve_eom`][jbubble.solver.solve_eom] gives the step count:

```{.python continuation}
import diffrax
import numpy as np

from jbubble import solve_eom
from jbubble.utils.gridsweep import GridSweep


def response(R0, pressure):
    eom, pulse = free_bubble(R0=R0, freq=1e6, pressure=pressure)
    solution = solve_eom(eom, pulse, save_spec=SaveSpec(256))
    return {
        "ratio": solution.ys.R.max() / R0,
        "converged": diffrax.is_successful(solution.result),
        "num_steps": solution.stats["num_steps"],
    }


search_space = {
    "R0": jnp.linspace(1e-6, 6e-6, 24),  # [m]
    "pressure": jnp.linspace(20e3, 300e3, 8),  # [Pa]
}
sweep = GridSweep(response, search_space, progress=False)
grid = sweep.run()

ratio = np.where(grid["converged"], grid["ratio"], np.nan)  # mask failures
print(grid["ratio"].shape)  # (24, 8): R0 by pressure
print(f"{sweep.workers} workers, {sweep.per_worker} points per chunk")
print(f"steps per simulation: {grid['num_steps'].min()} to {grid['num_steps'].max()}")
```

A failed solve returns `inf` samples, so a metric such as the peak radius is `inf` there. Mask it with `converged` before you plot or average the grid.

For grids too large to hold in memory, iterate over [`batches`][jbubble.utils.gridsweep.GridSweep.batches] instead of calling `run`. Each batch is a `(params, outputs)` pair of flat arrays, so you can stream results to disk or keep a running summary:

```{.python continuation}
best = (0.0, None)
for params, outputs in GridSweep(response, search_space, progress=False).batches():
    ratios = np.where(outputs["converged"], outputs["ratio"], 0.0)
    i = ratios.argmax()
    if ratios[i] > best[0]:
        best = (ratios[i], (params["R0"][i], params["pressure"][i]))
R0_best, p_best = best[1]
print(f"largest R/R0 = {best[0]:.2f} at R0 = {R0_best * 1e6:.2f} µm, {p_best / 1e3:.0f} kPa")
```

If you stop iterating early, for example with `break`, `GridSweep` cancels the chunks that haven't started.

## Rerun a sweep with new fixed values

A parameter that you don't sweep, such as the drive frequency of a radius-by-pressure map, can still change between runs. Pass its value in `fixed`: `GridSweep` passes it to the function as a keyword argument, the same at every grid point, and the compiled program takes it as an argument. To rerun the sweep with a new value, pass the value to `run` or `batches`. The rerun reuses the compiled program, so it costs only the solves:

```{.python continuation}
def response_at(R0, pressure, freq):
    eom, pulse = free_bubble(R0=R0, freq=freq, pressure=pressure)
    solution = solve_eom(eom, pulse, save_spec=SaveSpec(256))
    return solution.ys.R.max() / R0


sweep = GridSweep(response_at, search_space, fixed={"freq": 1e6}, progress=False)
at_1MHz = sweep.run()
at_2MHz = sweep.run(fixed={"freq": 2e6})  # reuses the compiled program
print(f"largest R/R0: {at_1MHz.max():.2f} at 1 MHz, {at_2MHz.max():.2f} at 2 MHz")
```

If the function closes over a value instead, the value is a constant of the compiled program, so a new value needs a new `GridSweep`, which traces and compiles the function again. For an interactive figure, such as a map that follows a slider, put every parameter that the user can change in `fixed`.

A fixed value can be a number, an array, or a PyTree of them, such as a dict or an Equinox module like a [`NewtonianMedium`][jbubble.bubble.medium.NewtonianMedium]. A new value must keep the PyTree structure and the shapes of the default, and `GridSweep` casts it to the dtype of the default. The cast can't change the kind of a value, so if a parameter takes floats, give it a float default, such as `1.0` rather than `1`. Names that a run leaves out keep their defaults, which the `fixed` attribute holds.

## Choose workers and devices

| Argument | Default | What it does |
|---|---|---|
| `workers` | One per CPU core available to the process, up to 31 per CPU device; one per device on a GPU or TPU | Number of chunks evaluated at the same time |
| `devices` | Every GPU or TPU; on CPU, as many CPU devices as the workers need, one for up to 31 workers | Devices that run the chunks |
| `batch_size` | `512` | Grid points per batch; each worker evaluates about `batch_size / workers` points per call |
| `batching` | `"auto"`: `"map"` on a CPU, `"vmap"` on a GPU or TPU | How a chunk evaluates its points: one after another with `jax.lax.map`, or as one batch with `jax.vmap` |

On CPU, worker threads share one JAX device and run in parallel, so you don't set `XLA_FLAGS` or `JAX_NUM_CPU_DEVICES`. XLA, the compiler behind JAX, runs at most 32 computations at a time on a CPU device, so to use more than 31 cores, set `JAX_NUM_CPU_DEVICES` to the number of cores divided by 31, rounded up, before you import JAX. To leave cores free on a shared machine, or in a container whose CPU quota Python can't see, pass `workers`:

```{.python continuation}
polite = GridSweep(response, search_space, workers=4, progress=False)
print(polite.workers, polite.per_worker)
```

Worker threads don't inherit JAX settings that a `with` block sets for the calling thread only, such as `jax.debug_nans(True)`. Set those with `jax.config.update` instead. Host callbacks inside the function, such as `jax.debug.print`, can run from several threads at once.

### Map and vmap chunks

On a CPU, `GridSweep` evaluates the points of a chunk one after another by default, with `jax.lax.map` inside one compiled program. A chunk then costs the sum of its points' solves, a point that hits `max_steps` costs only its own steps, and each point gives the same bits as a single call of the function, whatever the chunk size. XLA doesn't promise this bitwise agreement, but jbubble's tests check it. On a GPU or TPU, `GridSweep` evaluates each chunk as one batch with `jax.vmap`, because `jax.lax.map` would evaluate one point at a time. A batched solve steps in lockstep until its slowest point finishes, and it rounds differently from a single call.

Which mode is faster on a CPU depends on whether XLA compiles each loop of the solve into one kernel. Where it doesn't, each solver step runs as many small kernels, each dispatched separately: a map chunk dispatches them once for each point, and a vmap chunk once for all of its points.

- **Explicit solvers.** With an explicit solver, such as the default `Dopri5`, jaxlib 0.12 compiles each loop of a map chunk into one kernel. Under `jax.vmap`, the samples that a solve saves become batched scatters, which keep the batched loop from compiling into one kernel. So map chunks are usually faster, most of all when each solve saves many samples and the points take different numbers of steps. When every point saves a few samples and takes about the same number of steps, vmap chunks can be faster: 1.4 to 1.8 times as fast on a near-uniform grid that saves two samples per solve, in provisional measurements on an Apple M4 Max.
- **Implicit solvers.** An implicit solver, such as the `Kvaerno5` of [`SolverConfig.stiff`][jbubble.solver.SolverConfig.stiff], solves linear systems with LAPACK at every step, and XLA doesn't compile a loop that calls LAPACK into one kernel, in either mode. So vmap chunks are faster: in provisional measurements on an Apple M4 Max, map chunks of `Kvaerno5` solves reached only about 0.5 to 0.7 times their throughput. To sweep with an implicit solver, pass `batching="vmap"`.

To choose a mode yourself, pass `batching="map"` or `batching="vmap"`; the `batching` attribute holds the mode that a sweep uses. Before a long sweep, time a small one in each mode.

A map chunk takes as long as all of its points together, so smaller chunks balance the load better across workers, at no cost to reproducibility: map results don't depend on the chunk size. To get smaller chunks, lower `batch_size`, so that the grid splits into several chunks per worker. Each chunk holds `ceil(batch_size / workers)` points:

```{.python continuation}
balanced = GridSweep(response, search_space, batch_size=64, workers=8, progress=False)
print(balanced.per_worker, "points per chunk")  # 8: three chunks per worker
```

A vmap chunk takes as many steps as its slowest point. To see how much of that work goes to unfinished points, compute the lockstep efficiency of each chunk: its mean step count divided by its largest. Chunk `c` holds the grid points `c * per_worker` to `(c + 1) * per_worker - 1` in grid order, so you can split the flat step counts at multiples of `per_worker`:

```{.python continuation}
batched = GridSweep(response, search_space, batching="vmap", progress=False)
steps = batched.run()["num_steps"].ravel()  # grid order
chunks = np.split(steps, np.arange(batched.per_worker, steps.size, batched.per_worker))
efficiency = np.array([chunk.mean() / chunk.max() for chunk in chunks])
print(f"lockstep efficiency: {efficiency.min():.2f} to {efficiency.max():.2f} per chunk")
```

An efficiency of 1 means that every point of the chunk takes the same number of steps. In a map chunk, each point takes only its own steps, so the efficiency doesn't apply.

### CPU and GPU

On a CPU, parallelism comes from the worker threads, and each chunk is small: with 16 workers and the default batch size, 32 points. On a GPU, each device runs one chunk at a time as a single batched program. A batched program steps until its slowest member finishes, so every point of a chunk waits for the stiffest or most violently collapsing point in it.

jbubble's performance on GPUs isn't characterised yet, so before a large sweep, time a small one on each device. To run on the CPU when a GPU is present, set `JAX_PLATFORMS=cpu` before you import JAX.

## Make sweeps reproducible

With map chunks, the default on a CPU, each point gives the same bits as a single call of the function, so the results don't depend on the chunk size, `per_worker`, or on the number of workers or devices:

```{.python continuation}
coarse = GridSweep(
    response, search_space, batch_size=192, workers=2, batching="map", progress=False
)
fine = GridSweep(
    response, search_space, batch_size=8, workers=4, batching="map", progress=False
)
same = np.array_equal(coarse.run()["ratio"], fine.run()["ratio"])
sizes = f"{coarse.per_worker} and {fine.per_worker}"
print(f"map chunks of {sizes} points, bitwise identical:", same)
```

With vmap chunks, the default on a GPU, the results for a given chunk size don't depend on the number of workers or devices: a parallel sweep is bitwise identical to a serial one (`workers=1`) with the same chunk size. By default, `per_worker` depends on the core count and the grid size, and a different chunk size compiles a different program, which can shift results near a violent collapse by more than the solver tolerances. To get the same vmap chunks on any machine, pass `workers` and `batch_size` explicitly:

```{.python continuation}
parallel = GridSweep(
    response, search_space, batch_size=64, workers=4, batching="vmap", progress=False
)
serial = GridSweep(
    response, search_space, batch_size=16, workers=1, batching="vmap", progress=False
)
assert parallel.per_worker == serial.per_worker == 16
same = np.array_equal(parallel.run()["ratio"], serial.run()["ratio"])
print("vmap chunks of 16 points, bitwise identical:", same)
```

`batching="auto"` follows the platform, so to get the same results on a CPU and a GPU, pass `batching` too. A different CPU, or another version of JAX, can still change the results slightly.

## Save and load results

`GridSweep.run` returns NumPy arrays, so NumPy can save them. `np.savez` writes named arrays to one `.npz` file, and `np.load` reads them back:

```{.python continuation}
import pathlib
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    path = pathlib.Path(tmp) / "sweep.npz"
    np.savez(
        path,
        R0=np.asarray(search_space["R0"]),
        pressure=np.asarray(search_space["pressure"]),
        **grid,
    )
    with np.load(path) as npz:
        arrays = dict(npz)
print(sorted(arrays), arrays["ratio"].shape)
```

For a full sweep with a response map and a linear-resonance overlay, see the example [Parameter sweeps](../examples/05_parameter_sweeps.md).
