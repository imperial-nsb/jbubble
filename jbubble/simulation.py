"""High-level helpers for running bubble dynamics simulations."""

from __future__ import annotations

import warnings
from typing import Any, cast

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.typing import ArrayLike

from .bubble.eom import EquationOfMotion
from .bubble.state import BubbleState
from .pulse import Pulse
from .pulse.base import _concrete
from .solver import SaveSpec, SolverConfig, solve_eom

__all__ = ["SimulationResult", "run_simulation"]


class SimulationResult(eqx.Module):
    r"""Output of [`run_simulation`][jbubble.simulation.run_simulation].

    Generalises over any [`BubbleState`][jbubble.bubble.state.BubbleState]
    subclass: when you add degrees of freedom, such as temperature, to the
    state, this class needs no changes.

    All array quantities are in SI units, sampled at `ts`.

    Attributes
    ----------
    ts : jax.Array, shape (N,)
        Time points [s].
    state : BubbleState, each field shape (N,)
        Full state trajectory. `state.R` is the bubble radius and
        `state.R_dot` the radial velocity.
    state_dot : BubbleState, each field shape (N,)
        Time-derivative trajectory, $\mathrm{d}(\text{state})/\mathrm{d}t$,
        that the equation of motion returns. `state_dot.R_dot` is the
        radial acceleration $\ddot{R}(t)$.
    driving_pressure : jax.Array, shape (N,)
        Applied acoustic pressure at the bubble [Pa].
    converged : jax.Array
        Boolean scalar: `True` if the ODE solver converged successfully.
    """

    ts: jax.Array
    state: BubbleState
    state_dot: BubbleState
    driving_pressure: jax.Array
    converged: jax.Array

    # ── convenience accessors ──────────────────────────────────────────────────

    @property
    def radius(self) -> jax.Array:
        """Bubble wall radius $R(t)$ [m]."""
        return self.state.R

    @property
    def radial_velocity(self) -> jax.Array:
        r"""Bubble wall velocity $\dot{R}(t)$ [m/s]."""
        return self.state.R_dot

    @property
    def radial_acceleration(self) -> jax.Array:
        r"""Bubble wall acceleration $\ddot{R}(t)$ [m/s²], from the equation of motion."""
        return self.state_dot.R_dot

    def sample_radius(
        self,
        t_obs: ArrayLike,
        t_shift: ArrayLike = 0.0,
        *,
        fill_before: ArrayLike | None = None,
    ) -> jax.Array:
        r"""Sample the radius $R(t_\text{obs} - t_\text{shift})$ via $C^1$ cubic Hermite interpolation.

        Evaluates a uniformly saved trajectory at arbitrary observation times
        shifted by `t_shift`, using both `radius` and `radial_velocity` on
        each grid interval so the interpolant is $C^1$ and
        $\partial R / \partial t_\text{shift} = -\dot{R}$. Query times before
        `ts[0]` return `fill_before` (defaulting to the equilibrium radius
        `state.R0[0]`).

        Decoupling `t_shift` from the ODE solve clock keeps adaptive solver
        steps fixed and avoids differentiating through solver save times.

        Parameters
        ----------
        t_obs : ArrayLike
            Observation timestamps [s]. Any shape.
        t_shift : ArrayLike, optional
            Observation delay $t_\text{shift}$ [s] in the convention
            $t_\text{obs} = t_\text{drive} + t_\text{shift}$, so positive
            `t_shift` delays the simulated waveform relative to `t_obs`.
            Default: `0.0`.
        fill_before : ArrayLike, optional
            Radius returned when $t_\text{obs} - t_\text{shift} < \text{ts}[0]$
            [m]. Default: `self.state.R0[0]`.

        Returns
        -------
        jax.Array
            Interpolated radius [m] with the broadcast shape of `t_obs` and
            `t_shift`.

        Raises
        ------
        ValueError
            If the simulation has fewer than two samples or concrete `ts` are
            not strictly increasing and uniformly spaced (use
            `SaveSpec(num_samples=...)`).
        """
        R = self.radius
        R_dot = self.radial_velocity
        m = R.shape[0]
        if m < 2:
            raise ValueError(
                f"sample_radius requires at least 2 saved samples, got {m}."
            )
        concrete_ts = _concrete(self.ts)
        if concrete_ts is not None:
            dts = np.diff(concrete_ts)
            if not (
                np.all(np.isfinite(concrete_ts))
                and np.all(dts > 0.0)
                and np.allclose(dts, dts[0], rtol=1e-5, atol=0.0)
            ):
                raise ValueError(
                    "sample_radius requires a strictly increasing, uniformly "
                    "spaced SimulationResult (from SaveSpec(num_samples=...))."
                )

        t0 = self.ts[0]
        span = self.ts[-1] - t0
        h = span / (m - 1)
        t_query = jnp.asarray(t_obs, dtype=self.ts.dtype) - jnp.asarray(
            t_shift, dtype=self.ts.dtype
        )
        s = jnp.clip(t_query - t0, 0.0, span) / h
        i = jnp.clip(
            jnp.floor(jax.lax.stop_gradient(s)).astype(jnp.int32), 0, m - 2
        )
        u = s - i
        u2 = u * u
        u3 = u2 * u
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        r = (
            h00 * R[i]
            + h10 * h * R_dot[i]
            + h01 * R[i + 1]
            + h11 * h * R_dot[i + 1]
        )
        before = (
            self.state.R0[0]
            if fill_before is None
            else jnp.asarray(fill_before, dtype=R.dtype)
        )
        return jnp.where(t_query < t0, before, r)


def _simulate(
    eom: EquationOfMotion,
    pulse: Pulse,
    *,
    save_spec: SaveSpec | None = None,
    state0: Any = None,
    t_max: ArrayLike | None = None,
    config: SolverConfig | None = None,
    adjoint: diffrax.AbstractAdjoint | None = None,
    progress: bool = False,
    warn: bool = True,
) -> SimulationResult:
    """Solve and post-process, without the non-convergence warning.

    [`run_simulation`][jbubble.simulation.run_simulation] adds the warning
    on top of this. Callers that check `converged` themselves, such as a
    fitting loop, call this function directly.
    """
    sol = solve_eom(
        eom,
        pulse,
        y0=state0,  # None: solve_eom calls eom.initial_state()
        t_max=t_max,
        save_spec=save_spec,
        config=config,
        adjoint=adjoint,
        progress=progress,
    )

    ts = cast(jax.Array, sol.ts)
    ys = cast(BubbleState, sol.ys)
    ys_dot: BubbleState = jax.vmap(lambda t, x: eom(t, x, pulse))(ts, ys)

    return SimulationResult(
        ts=ts,
        state=ys,
        state_dot=ys_dot,
        driving_pressure=jax.vmap(pulse)(ts),
        converged=diffrax.is_successful(sol.result),
    )


def run_simulation(
    eom: EquationOfMotion,
    pulse: Pulse,
    *,
    save_spec: SaveSpec | None = None,
    state0: Any = None,
    t_max: ArrayLike | None = None,
    config: SolverConfig | None = None,
    adjoint: diffrax.AbstractAdjoint | None = None,
    progress: bool = False,
    warn: bool = True,
) -> SimulationResult:
    """Run a simulation and return the results in SI units.

    `run_simulation` works under `jax.jit` and `jax.vmap`, and you can
    differentiate it with `jax.grad`. If the solver fails, for example
    because it reaches `config.max_steps`, the samples after the failure
    are `inf` and `result.converged` is `False`. Called eagerly,
    `run_simulation` also warns. Under `jax.jit` or `jax.vmap` it can't
    inspect the flag, so check `result.converged` yourself.

    Parameters
    ----------
    eom : EquationOfMotion
        Assembled equation of motion, such as
        [`KellerMiksis`][jbubble.bubble.eom.KellerMiksis].
    pulse : Pulse
        Driving pulse.
    save_spec : SaveSpec, optional
        Output sampling specification (number of evenly spaced samples, or
        explicit times via `SaveSpec(ts=...)`). `None` uses
        [`SaveSpec()`][jbubble.solver.SaveSpec], 1024 evenly spaced time
        points.
    state0 : BubbleState, optional
        Initial state. `None` uses `eom.initial_state()`. A zero `R0` or
        `P_gas0`, the `BubbleState` defaults, is filled from `eom`, so
        `BubbleState(R=1.2 * R0)` starts at rest at 1.2 times the
        equilibrium radius. You can also build the state with
        `eom.initial_state(R=..., R_dot=...)`. For an empty cavity, set
        `P_gas0` to a tiny positive value, such as `1e-12`.
    t_max : float, optional
        Integration end time [s]. `None` uses `pulse.t_end`.
    config : SolverConfig, optional
        ODE solver settings. `None` uses
        [`SolverConfig()`][jbubble.solver.SolverConfig].
    adjoint : diffrax.AbstractAdjoint, optional
        How `jax.grad` differentiates through the solve. `None` uses
        `diffrax.RecursiveCheckpointAdjoint()`. Pass `diffrax.ForwardMode()`
        to use `jax.jacfwd`.
    progress : bool
        Whether to show a text progress meter. Default: `False`.
    warn : bool
        Whether to warn when an eager solve does not converge. Set to `False`
        when the caller checks `result.converged` itself. Default: `True`.

    Returns
    -------
    SimulationResult
        Trajectory, time derivatives, driving pressure, and convergence
        flag.

    Warns
    -----
    UserWarning
        If the solver didn't converge and `run_simulation` runs outside
        `jax.jit` and `jax.vmap`.
    """
    result = _simulate(
        eom,
        pulse,
        save_spec=save_spec,
        state0=state0,
        t_max=t_max,
        config=config,
        adjoint=adjoint,
        progress=progress,
    )

    converged = result.converged
    if warn and not isinstance(converged, Tracer) and not bool(jnp.all(converged)):
        warnings.warn(
            "ODE solver did not converge, so the trajectory is incomplete: "
            "samples after the failure are inf. Check `result.converged`. "
            "If the solver reached `max_steps`, raise "
            "`SolverConfig(max_steps=...)`, or use `SolverConfig.stiff()` for "
            "a stiff problem.",
            UserWarning,
            stacklevel=2,
        )
    return result
