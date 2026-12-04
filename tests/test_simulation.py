"""Tests for jbubble.simulation."""

import warnings

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jbubble import SaveSpec, SolverConfig, run_simulation
from jbubble.bubble.state import BubbleState
from jbubble.simulation import SimulationResult


class TestRunSimulation:
    def test_returns_simulation_result(self, simple_eom, sine_pulse):
        result = jax.jit(run_simulation)(
            simple_eom,
            sine_pulse,
            save_spec=SaveSpec(num_samples=200),
            t_max=5e-6,
        )
        assert isinstance(result, SimulationResult)

    def test_output_shapes(self, simple_eom, sine_pulse):
        N = 300
        result = jax.jit(run_simulation)(
            simple_eom,
            sine_pulse,
            save_spec=SaveSpec(num_samples=N),
            t_max=5e-6,
        )
        assert result.ts.shape == (N,)
        assert result.state.R.shape == (N,)
        assert result.state.R_dot.shape == (N,)
        assert result.state_dot.R_dot.shape == (N,)
        assert result.driving_pressure.shape == (N,)

    def test_converges(self, simple_eom, sine_pulse):
        result = jax.jit(run_simulation)(
            simple_eom,
            sine_pulse,
            save_spec=SaveSpec(num_samples=200),
            t_max=5e-6,
        )
        assert bool(result.converged)

    def test_initial_radius_is_R0(self, simple_eom, sine_pulse):
        result = jax.jit(run_simulation)(
            simple_eom,
            sine_pulse,
            save_spec=SaveSpec(num_samples=200),
            t_max=5e-6,
        )
        assert float(result.radius[0]) == pytest.approx(simple_eom.R0, rel=1e-4)

    def test_bubble_oscillates(self, simple_eom, sine_pulse):
        result = jax.jit(run_simulation)(
            simple_eom,
            sine_pulse,
            save_spec=SaveSpec(num_samples=500),
            t_max=10e-6,
        )
        R_max = float(result.radius.max())
        R_min = float(result.radius.min())
        assert R_max > simple_eom.R0  # expansion
        assert R_min < simple_eom.R0  # compression


class TestSimulationResultAccessors:
    @pytest.fixture
    def result(self, simple_eom, sine_pulse):
        return jax.jit(run_simulation)(
            simple_eom,
            sine_pulse,
            save_spec=SaveSpec(num_samples=200),
            t_max=5e-6,
        )

    def test_radius(self, result):
        assert jnp.allclose(result.radius, result.state.R)

    def test_radial_velocity(self, result):
        assert jnp.allclose(result.radial_velocity, result.state.R_dot)

    def test_radial_acceleration(self, result):
        assert jnp.allclose(result.radial_acceleration, result.state_dot.R_dot)


class TestConvergenceWarning:
    """`run_simulation` warns about a failed solve only when it can see the flag."""

    _TOO_FEW_STEPS = SolverConfig(max_steps=20)

    def test_warns_when_called_eagerly(self, simple_eom, sine_pulse):
        with pytest.warns(UserWarning, match="did not converge"):
            result = run_simulation(
                simple_eom,
                sine_pulse,
                save_spec=SaveSpec(50),
                t_max=5e-6,
                config=self._TOO_FEW_STEPS,
            )
        assert not bool(result.converged)
        assert bool(jnp.isinf(result.radius[-1]))

    def test_silent_and_callback_free_under_jit(self, simple_eom, sine_pulse):
        def simulate(eom, pulse):
            return run_simulation(
                eom,
                pulse,
                save_spec=SaveSpec(50),
                t_max=5e-6,
                config=self._TOO_FEW_STEPS,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = jax.jit(simulate)(simple_eom, sine_pulse)
        assert not bool(result.converged)
        # diffrax's own `eqx.error_if` adds a `pure_callback` that runs only if
        # it raises; jbubble adds no `debug_callback`.
        jaxpr = str(jax.make_jaxpr(simulate)(simple_eom, sine_pulse))
        assert "debug_callback" not in jaxpr

    def test_no_warning_when_converged(self, simple_eom, sine_pulse):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            run_simulation(simple_eom, sine_pulse, save_spec=SaveSpec(50), t_max=2e-6)

    def test_warn_false_suppresses_warning_eagerly(self, simple_eom, sine_pulse):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = run_simulation(
                simple_eom,
                sine_pulse,
                save_spec=SaveSpec(50),
                t_max=5e-6,
                config=SolverConfig(max_steps=1),
                warn=False,
            )
        assert not bool(result.converged)


class TestInitialState:
    def test_partial_state0_is_filled_from_the_eom(self, simple_eom, sine_pulse):
        R0 = simple_eom.R0
        result = run_simulation(
            simple_eom,
            sine_pulse,
            save_spec=SaveSpec(100),
            t_max=5e-6,
            state0=BubbleState(R=jnp.asarray(1.2 * R0)),
        )
        assert bool(result.converged)
        assert float(result.radius[0]) == pytest.approx(1.2 * R0, rel=1e-14)
        assert float(result.state.R0[0]) == R0
        expected = simple_eom.initial_state(R=1.2 * R0)
        assert float(result.state.P_gas0[0]) == pytest.approx(
            float(expected.P_gas0), rel=1e-15
        )


class TestAdjoint:
    def test_forward_mode_jacobian_matches_reverse_mode(self, simple_eom, sine_pulse):
        def peak(mu, adjoint=None):
            eom = eqx.tree_at(lambda e: e.medium.mu.val, simple_eom, mu)
            result = run_simulation(
                eom, sine_pulse, save_spec=SaveSpec(200), t_max=5e-6, adjoint=adjoint
            )
            return jnp.max(result.radius)

        mu = jnp.asarray(1e-3)
        g_forward = jax.jit(jax.jacfwd(lambda m: peak(m, diffrax.ForwardMode())))(mu)
        g_reverse = jax.jit(jax.grad(peak))(mu)
        assert bool(jnp.isfinite(g_forward)) and float(g_forward) < 0.0
        assert jnp.allclose(g_forward, g_reverse, rtol=1e-6)


class TestSampleRadius:
    def test_matches_nodes_at_zero_shift(self, simple_eom, sine_pulse):
        res = run_simulation(
            simple_eom, sine_pulse, save_spec=SaveSpec(128), t_max=4e-6
        )
        sampled = res.sample_radius(res.ts)
        assert jnp.allclose(sampled, res.radius, rtol=1e-14, atol=0.0)

    def test_pre_drive_fill_before(self, simple_eom, sine_pulse):
        res = run_simulation(
            simple_eom, sine_pulse, save_spec=SaveSpec(128), t_max=4e-6
        )
        t_obs = jnp.array([0.0, 0.25e-6, 0.5e-6, 2.0e-6])
        sampled = res.sample_radius(t_obs, t_shift=0.6e-6)
        assert float(sampled[0]) == pytest.approx(simple_eom.R0, rel=1e-14)
        assert float(sampled[1]) == pytest.approx(simple_eom.R0, rel=1e-14)
        assert float(sampled[2]) == pytest.approx(simple_eom.R0, rel=1e-14)
        assert float(sampled[3]) == pytest.approx(
            float(res.sample_radius(jnp.array(1.4e-6))), rel=1e-14
        )
        custom = res.sample_radius(t_obs[:2], t_shift=0.6e-6, fill_before=1.23e-6)
        assert jnp.allclose(custom, jnp.full(2, 1.23e-6), rtol=1e-14)

    def test_shift_derivative_matches_velocity_and_fd(self, simple_eom, sine_pulse):
        res = run_simulation(
            simple_eom, sine_pulse, save_spec=SaveSpec(512), t_max=4e-6
        )
        # Exact node derivative: d R(t_obs - tau) / d tau == -R_dot(t_obs - tau)
        idx = jnp.array([50, 120, 250, 400])
        grad_nodes = jax.jacfwd(lambda tau: res.sample_radius(res.ts[idx], tau))(
            jnp.asarray(0.0)
        )
        assert jnp.allclose(grad_nodes, -res.radial_velocity[idx], rtol=1e-12)

        # Midpoint central finite difference at non-zero t_shift
        t_mid = 0.5 * (res.ts[200] + res.ts[201]) + 0.3e-6
        tau0 = jnp.asarray(0.3e-6)
        eps = 1e-12
        d_ad = float(jax.grad(lambda tau: res.sample_radius(t_mid, tau))(tau0))
        d_fd = float(
            (
                res.sample_radius(t_mid, tau0 + eps)
                - res.sample_radius(t_mid, tau0 - eps)
            )
            / (2.0 * eps)
        )
        assert d_ad == pytest.approx(d_fd, rel=1e-5)

    def test_jit_vmap_and_forward_mode(self, simple_eom, sine_pulse):
        t_obs = jnp.linspace(0.5e-6, 4.0e-6, 50)

        def forward(tau, adjoint):
            res = run_simulation(
                simple_eom,
                sine_pulse,
                save_spec=SaveSpec(256),
                t_max=4e-6,
                adjoint=adjoint,
            )
            return res.sample_radius(t_obs, t_shift=tau)

        taus = jnp.array([0.1e-6, 0.25e-6])
        jac_fwd = jax.jit(
            jax.vmap(
                lambda tau: jax.jacfwd(lambda t: forward(t, diffrax.ForwardMode()))(tau)
            )
        )(taus)
        jac_rev = jax.jit(
            jax.vmap(
                lambda tau: jax.jacrev(
                    lambda t: forward(t, diffrax.RecursiveCheckpointAdjoint())
                )(tau)
            )
        )(taus)
        assert jnp.all(jnp.isfinite(jac_fwd))
        assert jnp.allclose(jac_fwd, jac_rev, rtol=1e-12, atol=0.0)

    def test_rejects_non_uniform_ts(self, simple_eom, sine_pulse):
        ts = jnp.array([0.0, 0.2e-6, 1.0e-6, 3.0e-6])
        res = run_simulation(
            simple_eom, sine_pulse, save_spec=SaveSpec(ts=ts), t_max=3e-6
        )
        with pytest.raises(ValueError, match="uniformly spaced"):
            res.sample_radius(jnp.array([0.5e-6]))
