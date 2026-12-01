import numpy as np
import torch


def _bounds(action_space):
    """The Box bounds as flat float tensors (on the CPU)."""
    low = torch.as_tensor(action_space.low, dtype=torch.float32).reshape(-1)
    high = torch.as_tensor(action_space.high, dtype=torch.float32).reshape(-1)
    return low, high


def _draw(rng, action):
    """Standard normal draws shaped like action, on its device."""
    draw = rng.standard_normal(tuple(action.shape), dtype=np.float32)
    return torch.as_tensor(draw, device=action.device)


def _clip(action, low, high):
    """action clipped to the bounds, on the action's device."""
    return torch.clamp(action, low.to(action.device), high.to(action.device))


# Ornstein-Uhlenbeck Process
# Adapted from https://github.com/vitchyr/rlkit/blob/master/rlkit/exploration_strategies/ou_strategy.py
class OUNoise(object):
    """
    Ornstein-Uhlenbeck exploration noise for Box action spaces, with sigma
    decaying from max_sigma to min_sigma over decay_period steps. Actions are
    clipped to the space bounds. Built from the (Box) action space of an agent.

    get_action takes action tensors [N, action_dim], with one process per row
    (e.g. per env of a vector env): the state has the actions' shape, created
    at the first call after reset, and a call with another shape raises.
    reset() restarts every process, reset(rows) those of the rows given (e.g.
    the envs whose episode ended). Draws come from the noise's own numpy
    Generator (seed). sigma is in the action's units.
    """

    def __init__(
        self,
        action_space,
        mu=0.0,
        theta=0.15,
        max_sigma=0.3,
        min_sigma=0.3,
        decay_period=100000,
    ):
        self.mu = mu
        self.theta = theta
        self.sigma = max_sigma
        self.max_sigma = max_sigma
        self.min_sigma = min_sigma
        self.decay_period = decay_period
        self.low, self.high = _bounds(action_space)
        self.seed()
        self.reset()

    def seed(self, seed=None):
        """Seeds the draws (None: a non-deterministic seed)."""
        self.rng = np.random.default_rng(seed)

    def reset(self, rows=None):
        """
        Restarts the processes: all of them (None; the state is created at
        the next call), or those of rows (indices or a boolean mask of the
        rows, e.g. the envs whose episode ended).
        """
        if rows is None or getattr(self, "state", None) is None:
            self.state = None
            return
        rows = torch.as_tensor(np.asarray(rows), device=self.state.device)
        self.state[rows] = float(self.mu)

    def evolve_state(self, shape, device):
        """One step of the OU processes, state of the given shape."""
        if self.state is None:
            self.state = torch.full(shape, float(self.mu), device=device)
        elif self.state.shape != shape:
            raise ValueError(
                f"OUNoise has a state of shape {tuple(self.state.shape)}, got "
                f"actions of shape {tuple(shape)}: one process per row, call "
                "reset() to start new ones."
            )
        draw = torch.as_tensor(
            self.rng.standard_normal(tuple(shape), dtype=np.float32), device=device
        )
        x = self.state.to(device)
        self.state = x + self.theta * (self.mu - x) + self.sigma * draw
        return self.state

    def get_action(self, action, t=0, **kwargs):
        """
        Noisy actions [N, action_dim] (tensor) at step t (for the sigma
        decay), clipped to the bounds.
        """
        ou_state = self.evolve_state(action.shape, action.device)
        self.sigma = self.max_sigma - (self.max_sigma - self.min_sigma) * min(
            1.0, t / self.decay_period
        )
        return _clip(action + ou_state, self.low, self.high)


class NormalNoise(object):
    """
    Gaussian exploration noise for Box action spaces, with std sigma times
    the half-range (high - low) / 2 of each dimension: sigma is relative to
    the bounds, i.e. the std in the normalized [-1, 1] space of a tanh actor
    (0.1 by default, as TD3; a scalar or one value per dimension). Actions
    are clipped to the space bounds. Built from the (Box) action space of an
    agent.

    get_action takes action tensors [N, action_dim] and draws independently
    per row, from the noise's own numpy Generator (seed).
    """

    def __init__(self, action_space, sigma=0.1):
        self.low, self.high = _bounds(action_space)
        self.sigma = sigma
        sigma = torch.as_tensor(np.asarray(sigma, np.float32).reshape(-1))
        self.std = sigma * (self.high - self.low) / 2
        self.seed()
        self.reset()

    def seed(self, seed=None):
        """Seeds the draws (None: a non-deterministic seed)."""
        self.rng = np.random.default_rng(seed)

    def reset(self, rows=None):
        """Nothing to restart (the draws are independent)."""

    def get_action(self, action, **kwargs):
        """Noisy actions [N, action_dim] (tensor), clipped to the bounds."""
        noise = _draw(self.rng, action) * self.std.to(action.device)
        return _clip(action + noise, self.low, self.high)
