"""TGPO reconstruction for this fixed ordered Franka task, from paper Eqs. 3--6.

Temporal state is advanced at control_dt, including during coarse policy predictions. Training uses the same approximate servo as
MPPI; final physical acceptance must still use MuJoCo and the original STL.
"""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


class Actor(nn.Module):
    hidden: tuple
    initial_log_std: float = -1.
    curriculum_phase_minima: tuple = (1., 1., 1.)
    bounded_mean: bool = False

    @nn.compact
    def __call__(self, features):
        x = features
        for size in self.hidden:
            x = nn.tanh(nn.Dense(size, kernel_init=nn.initializers.orthogonal(np.sqrt(2)),
                                 precision=jax.lax.Precision.HIGHEST)(x))
        mean = nn.Dense(7, kernel_init=nn.initializers.orthogonal(.01),
                        precision=jax.lax.Precision.HIGHEST)(x)
        if self.curriculum_phase_minima != (1., 1., 1.):
            phase = jnp.clip(jnp.rint(features[..., 26] * 3).astype(jnp.int32), 0, 2)
            scale = jnp.clip(features[..., -14], 0., 1.)
            minimum = jnp.asarray(self.curriculum_phase_minima)[phase]
            # The obstacle-free rehearsal and full-size scene both use the
            # original seven-joint mean. Only intermediate training is scaled.
            gain = jnp.where(scale == 0., 1., minimum + (1. - minimum) * scale)
            mean = mean * gain[..., None]
        if self.bounded_mean:
            mean = jnp.tanh(mean)
        log_std = self.param("log_std", nn.initializers.constant(self.initial_log_std), (7,))
        return mean, jnp.clip(log_std, -5., 1.)


class Critic(nn.Module):
    hidden: tuple

    @nn.compact
    def __call__(self, features):
        x = features
        for size in self.hidden:
            x = nn.tanh(nn.Dense(size, kernel_init=nn.initializers.orthogonal(np.sqrt(2)),
                                 precision=jax.lax.Precision.HIGHEST)(x))
        return nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.),
                        precision=jax.lax.Precision.HIGHEST)(x)[..., 0]


def gaussian_log_prob(mean, log_std, latent, active=None):
    """Store the unsquashed latent; the tanh Jacobian cancels in PPO ratios."""
    terms = -.5 * ((latent - mean) * jnp.exp(-log_std)) ** 2 - log_std - .5 * jnp.log(2 * jnp.pi)
    return jnp.sum(terms if active is None else terms * active, axis=-1)


def generalized_advantage(rewards, values, terminal_value, done, gamma, gae_lambda):
    """Time-major [T,B], with explicit terminal masking (no terminal bootstrap)."""
    following = jnp.concatenate((values[1:], terminal_value[None]), axis=0)
    delta = rewards + gamma * following * (1 - done) - values
    def step(next_advantage, inputs):
        residual, terminal = inputs
        advantage = residual + gamma * gae_lambda * (1 - terminal) * next_advantage
        return advantage, advantage
    _, advantages = jax.lax.scan(step, jnp.zeros_like(terminal_value), (delta, done), reverse=True)
    return advantages, advantages + values


def ordered_time_mask(times, dimensions):
    """Legality of the active, chronologically ordered subgoal prefix."""
    return jnp.all(jnp.diff(times[..., :dimensions], axis=-1) >= 0, axis=-1)


def ordered_discrete_uniform(key, count, domain, dimensions):
    """Uniform over the bounded ordered grid, via per-row rejection.

    Sorting independent draws would bias this distribution. Inactive future
    coordinates do not constrain the active prefix's feasible domain.
    """
    draw = lambda k: jax.random.randint(k, (count, domain.shape[0]), domain[:, 0], domain[:, 1] + 1)
    if dimensions < 2:
        return draw(key)
    key, initial_key = jax.random.split(key)
    initial = draw(initial_key)
    def refill(carry):
        key, times = carry
        key, proposal_key = jax.random.split(key)
        proposal = draw(proposal_key)
        return key, jnp.where(ordered_time_mask(times, dimensions)[..., None], times, proposal)
    return jax.lax.while_loop(lambda carry: jnp.any(~ordered_time_mask(carry[1], dimensions)),
                              refill, (key, initial))[1]


def discrete_metropolis_hastings(key, times, domain, score, steps, warmup, proposal_steps, temperature,
                                hold_fixed_coordinates=False, select_best=False, ordered_dimensions=0):
    """Symmetric grid walk with rejection at boundaries, targeting exp(V/T)."""
    count = times.shape[0]
    values = score(times)
    def mh(carry, _):
        t, v, rng = carry
        rng, kp, ka = jax.random.split(rng, 3)
        delta = jax.random.randint(kp, t.shape, -proposal_steps, proposal_steps + 1)
        if hold_fixed_coordinates:
            # A G-only region has a prescribed entry instant, not a free F
            # time. Propose only along the nondegenerate coordinate axes. The
            # resulting grid proposal remains symmetric on the free domain.
            delta = jnp.where(domain[:, 0] == domain[:, 1], 0, delta)
        proposal = t + delta
        valid = jnp.all((proposal >= domain[:, 0]) & (proposal <= domain[:, 1]), axis=-1)
        if ordered_dimensions > 1:
            valid &= ordered_time_mask(proposal, ordered_dimensions)
        vp = score(jnp.where(valid[:, None], proposal, t))
        accept = valid & jnp.isfinite(vp) & (jnp.log(jax.random.uniform(ka, (count,))) < (vp - v) / temperature)
        t, v = jnp.where(accept[:, None], proposal, t), jnp.where(accept, vp, v)
        return (t, v, rng), (t, accept, v)
    (_, _, key), (chains, accepts, chain_values) = jax.lax.scan(mh, (times, values, key), None, length=steps)
    retained = chains[warmup:]
    index = (jnp.argmax(chain_values[warmup:], axis=0) if select_best
             else jax.random.randint(key, (count,), 0, retained.shape[0]))
    return retained[index, jnp.arange(count)], jnp.mean(accepts)


