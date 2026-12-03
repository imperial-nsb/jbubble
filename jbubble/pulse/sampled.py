"""Sampled pulse: an arbitrary waveform from discrete data points."""

from __future__ import annotations

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .base import Pulse, _concrete

__all__ = ["SampledPulse"]

_INTERPOLATIONS = ("linear", "cubic")


class SampledPulse(Pulse):
    r"""Acoustic pulse defined by an array of pressure samples.

    Evaluates the pressure at arbitrary times by interpolating the samples,
    and holds the first and last sample values outside `ts`:

    $$
    p(t) = s(t)\,
    w\bigl(t - t_s[0],\ t_s[N-1] - t_s[0]\bigr)
    $$

    where $s$ interpolates `pressures` $p_s$ at the sample times `ts` $t_s$, and
    $w$ is `envelope`. `interpolation` selects $s$:

    - `"linear"`, the default, joins the samples with straight lines, as
      `jnp.interp` does. The pressure is continuous, but its time derivative
      jumps at every sample time.
    - `"cubic"` is a $C^1$ piecewise-cubic Hermite interpolant with three-point
      parabolic slopes, so both $p(t)$ and $\mathrm{d}p/\mathrm{d}t$ are
      continuous across sample times. Use `"cubic"` when differentiating
      [`KellerMiksis`][jbubble.bubble.eom.KellerMiksis] solves driven by
      sampled waveforms. It reproduces any quadratic polynomial exactly and
      requires at least 3 samples.

    The sample times are absolute, so the active window runs from the
    first sample to the last: [`t_start`][jbubble.pulse.base.Pulse.t_start]
    is `ts[0]`, and `duration` is `ts[-1] - ts[0]`. To delay the waveform,
    shift `ts`. The `initial_time` field doesn't move the window; leave it
    at its default, or set it to `ts[0]` as
    [`from_uniform`][jbubble.pulse.sampled.SampledPulse.from_uniform] does.

    The inherited `envelope`, by default
    [`SoftRectangularEnvelope`][jbubble.pulse.envelope.SoftRectangularEnvelope],
    gates the signal to that window. Its sigmoid ramps are centred on the
    window edges, so it halves the first and last samples. To keep them at
    full value, pass a
    [`RectangularEnvelope`][jbubble.pulse.envelope.RectangularEnvelope] as
    `envelope`.

    Parameters
    ----------
    ts : jax.Array, shape (N,)
        Absolute sample times [s]. Must be monotonically increasing.
    pressures : jax.Array, shape (N,)
        Pressure values [Pa] at each sample time.
    interpolation : {"linear", "cubic"}
        Interpolant between samples. Keyword-only. Default: `"linear"`.

    Raises
    ------
    ValueError
        If `interpolation` is neither `"linear"` nor `"cubic"`, if
        `interpolation="cubic"` has fewer than 3 samples, or if `initial_time`
        is neither `0.0` nor `ts[0]`. The `initial_time` check runs only when
        both values are concrete, not traced.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from jbubble.pulse import SampledPulse
    >>> ts = jnp.linspace(5e-6, 15e-6, 1000)
    >>> pressures = 200e3 * jnp.sin(2 * jnp.pi * 1e6 * ts)
    >>> pulse = SampledPulse(ts=ts, pressures=pressures)
    >>> print(f"{pulse.t_start * 1e6:.1f} µs to {pulse.t_stop * 1e6:.1f} µs")
    5.0 µs to 15.0 µs
    """

    ts: jax.Array
    pressures: jax.Array
    interpolation: Literal["linear", "cubic"] = eqx.field(
        default="linear", kw_only=True, static=True
    )

    def __check_init__(self) -> None:
        if self.interpolation not in _INTERPOLATIONS:
            raise ValueError(
                f"interpolation must be one of {_INTERPOLATIONS}, "
                f"got {self.interpolation!r}."
            )
        if self.interpolation == "cubic" and self.ts.shape[0] < 3:
            raise ValueError(
                "SampledPulse with interpolation='cubic' needs at least 3 samples."
            )
        initial_time = _concrete(self.initial_time)
        ts = _concrete(self.ts)
        if initial_time is None or ts is None or ts.size == 0:
            return
        start, first = float(initial_time), float(ts[0])
        if start != 0.0 and not np.isclose(start, first, rtol=1e-6, atol=0.0):
            raise ValueError(
                "SampledPulse starts at its first sample time, ts[0] = "
                f"{first!r} s, so initial_time must be 0.0 or ts[0]; got "
                f"{start!r} s. To delay the waveform, shift ts instead."
            )

    @property
    def t_start(self) -> jax.Array:
        """First sample time, `ts[0]` [s], where the active window starts."""
        return self.ts[0]

    @property
    def duration(self) -> jax.Array:
        """Time from the first sample to the last, `ts[-1] - ts[0]` [s]."""
        return self.ts[-1] - self.ts[0]

    def _evaluate(self, t: jax.Array) -> jax.Array:
        if self.interpolation == "cubic":
            return _cubic_hermite(t, jnp.asarray(self.ts), jnp.asarray(self.pressures))
        return jnp.interp(t, self.ts, self.pressures)

    @staticmethod
    def from_uniform(
        pressures: jax.Array,
        dt: float,
        initial_time: float = 0.0,
        *,
        interpolation: Literal["linear", "cubic"] = "linear",
    ) -> SampledPulse:
        """Create a `SampledPulse` from uniformly spaced samples.

        Parameters
        ----------
        pressures : jax.Array, shape (N,)
            Pressure values [Pa].
        dt : float
            Time step between samples [s].
        initial_time : float
            Time of the first sample [s]. Default: `0.0`.
        interpolation : {"linear", "cubic"}
            Interpolant between samples. Keyword-only. Default: `"linear"`.

        Returns
        -------
        SampledPulse
            Pulse with `ts = initial_time + dt * arange(N)`, `initial_time`
            set to the time of the first sample, and `interpolation` set.
        """
        ts = initial_time + jnp.arange(pressures.shape[0]) * dt
        return SampledPulse(
            ts=ts,
            pressures=pressures,
            initial_time=initial_time,
            interpolation=interpolation,
        )


def _hermite_slope(j: jax.Array, ts: jax.Array, p: jax.Array) -> jax.Array:
    """Return the slope dp/dt [Pa/s] of the cubic interpolant at sample `j`.

    At an interior sample, the slope is the derivative of the parabola through
    the sample and its two neighbours (second-order accurate on non-uniform
    grids). Endpoints use the one-sided parabola through the first or last
    three samples.
    """
    n = ts.shape[0]
    a = jnp.clip(j - 1, 0, n - 3)
    h_lo = ts[a + 1] - ts[a]
    h_hi = ts[a + 2] - ts[a + 1]
    d_lo = (p[a + 1] - p[a]) / h_lo
    d_hi = (p[a + 2] - p[a + 1]) / h_hi
    inner = (h_hi * d_lo + h_lo * d_hi) / (h_lo + h_hi)
    first = d_lo - h_lo * (d_hi - d_lo) / (h_lo + h_hi)
    last = d_hi + h_hi * (d_hi - d_lo) / (h_lo + h_hi)
    return jnp.where(j == 0, first, jnp.where(j == n - 1, last, inner))


def _cubic_hermite(t: jax.Array, ts: jax.Array, p: jax.Array) -> jax.Array:
    """Evaluate the C1 cubic Hermite interpolant of `p` at time `t`."""
    tc = jnp.where(t < ts[0], ts[0], jnp.where(t > ts[-1], ts[-1], t))
    i = jnp.clip(jnp.searchsorted(ts, tc, side="right") - 1, 0, ts.shape[0] - 2)
    t0 = ts[i]
    h = ts[i + 1] - t0
    u = (tc - t0) / h
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    m_i = _hermite_slope(i, ts, p)
    m_next = _hermite_slope(i + 1, ts, p)
    return h00 * p[i] + h10 * h * m_i + h01 * p[i + 1] + h11 * h * m_next
