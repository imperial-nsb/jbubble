# Roadmap

This document lists the features and improvements planned for jbubble after 0.2.0. Plans change as research needs change, so none of these items has a release date. For what each release contains, see the [changelog](CHANGELOG.md).

## Physics models

- **Thermal gas, hysteretic shell, and gas diffusion models.** Exploratory work on these models lives on the `thermal-gas` branch. They join a release only after they pass physics regression tests against published references.
- **Confinement models.** jbubble 0.1 had experimental models for a bubble in a rigid tube and a bubble inside a spherical cavity, which 0.2.0 removes. Confinement models are planned to return with validated equations and tests.
- **Gilmore equation of motion.** jbubble 0.1 had a `Gilmore` equation of motion, which 0.2.0 removes because it hasn't been validated against published trajectories. The code lives on the `feature/gilmore` branch. It's planned to return once it's validated.
- **A σ0 constructor for the surface tension laws.** The Marmottant-type laws place the elastic regime with `R_buckle_ratio`, so changing `chi` also changes the resting tension σ0 = χ(1/r² − 1), where r is `R_buckle_ratio`. A planned `from_sigma0` constructor, for example `SmoothMarmottantSurfaceTension.from_sigma0(sigma0=0.020, chi=0.5, sigma_rupture=0.072)`, takes σ0 instead and derives the buckling ratio from `chi`, as in Marmottant et al. (2005) and Gümmer et al. (2021). Fitting or sweeping `chi` then keeps the bubble's resting state fixed. `R_buckle_ratio` stays for compatibility.

## Simulation and sweeps

- **`GridSweep` on `jax.shard_map`.** `GridSweep` compiles one executable per device and runs chunks on worker threads. Sharding the grid with `jax.shard_map` compiles once for all devices, but implicit solvers such as `Kvaerno5` fail under sharding until two upstream pull requests are released: [lineax#246](https://github.com/patrick-kidger/lineax/pull/246) and [equinox#1261](https://github.com/patrick-kidger/equinox/pull/1261). The switch is planned after those releases, if it's faster than worker threads on GPUs. The `GridSweep` API stays the same.
- **Saving and loading results.** jbubble 0.1 had HDF5 helpers, `export_hdf5` and `load_hdf5`, which 0.2.0 removes. A designed export for simulations and sweeps, in HDF5 or another format, is planned. A prototype is kept on the `feature/hdf5-io` branch.

## Parameter estimation and identifiability

The current `jbubble.fitting` module is kept as-is while the estimation layer is redesigned around the leaner solver and pulse primitives:

- **Forward-mode sensitivities and Jacobians.** Support forward-mode automatic differentiation alongside reverse-mode gradients for low-dimensional parameter vectors, providing exact residuals and Jacobians for nonlinear least squares and uncertainty quantification.
- **Differentiable observation operators and time alignment.** Compare simulated radial or acoustic trajectories directly against measurements using masked time-domain and spectral residuals, together with output-side C¹ cubic-Hermite delay shifts (`t_shift`) that avoid re-integrating the ODE when aligning arrival times.
- **Single-bubble and tied multi-bubble fitting.** Rework `jbubble.fitting` around multi-start nonlinear least squares (including Levenberg–Marquardt polish) over arbitrary parameter subsets, extending cleanly to cohorts of bubbles that share shell parameters while keeping per-bubble radii or arrival times separate.
- **Local and profile identifiability.** Expose Fisher information, local parameter covariance, and profile-likelihood diagnostics so users can assess which parameters are well-constrained by a measurement and which are practically non-identifiable.

## Documentation and infrastructure

- **Versioned documentation**, so the site keeps the docs of each release.
- **An interactive demo**, where you change a bubble's parameters and see its response without writing code.
- **Windows CI.** CI tests Linux and macOS. Testing on Windows too lets jbubble support it officially.

## How to contribute

To work on any of these items, first open an issue on [GitHub](https://github.com/imperial-nsb/jbubble/issues) to discuss the approach. For development guidelines, see [CONTRIBUTING.md](CONTRIBUTING.md).
