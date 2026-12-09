"""Shared path-integral costs and joint servo prediction."""
from typing import NamedTuple
import jax
import jax.numpy as jnp

class PenaltyState(NamedTuple):
    step: jax.Array
    recent: jax.Array
    primary: jax.Array
    backup: jax.Array

def relaxation(time, critical, initial, steady):
    """Paper Eq. 15, anchored once at mission time zero (not each MPC solve)."""
    fraction = jnp.minimum(time / jnp.maximum(critical, 1), 1.)
    return jnp.where(time < critical, initial + (steady - initial) * fraction, steady)

def importance_control_cost(nominal, perturbation, temperature, variance, exploration, correlation=0.):
    """Eq. 7 with R=lambda Sigma^-1; whiten time correlation explicitly.

    For rho=0 this is the paper's independent per-step proposal. The optional
    AR(1) extension uses the exact Gaussian precision, not an iid approximation.
    Inputs are commanded velocities before the servo's saturation/acceleration.
    """
    def whiten(value):
        return jnp.concatenate((value[..., :1, :],
            (value[..., 1:, :] - correlation * value[..., :-1, :]) / jnp.sqrt(1 - correlation ** 2)), axis=-2)
    mean, noise = whiten(nominal), whiten(perturbation)
    gamma = (exploration - 1) / (2 * exploration)
    return temperature / variance * jnp.sum(gamma * noise ** 2 + mean * noise + .5 * mean ** 2, axis=(-2, -1))

def predict_servo_step(q, reference, previous, target, limits, dt, speed, acceleration, error_limit, alpha):
    """Shared JAX prediction model for policy training and MPPI (not MuJoCo)."""
    velocity = jnp.clip(jnp.clip(target, -speed, speed),
                        previous - acceleration * dt, previous + acceleration * dt)
    reference = jnp.clip(reference + dt * velocity, q - error_limit, q + error_limit)
    reference = jnp.clip(reference, limits[:, 0] + .01, limits[:, 1] - .01)
    return q + alpha * (reference - q), reference, velocity
