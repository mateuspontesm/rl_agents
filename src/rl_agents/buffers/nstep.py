from collections import deque

import numpy as np

"""
N-step handler used by the replay buffers.
"""


class NStepHandler:
    """
    Keeps the last n_step steps (Step, one entry per env for vector envs) and
    builds the n-step transition starting at the oldest one. It is a
    continuous window across episodes: get_n_step_transition stops summing
    rewards at the first done, so the next episode's steps are ignored.
    """

    def __init__(
        self,
        n_step,
        gamma=0.99,
    ):

        # Save parameters:
        self.n_step = n_step
        self.gamma = gamma

        # Last n_step steps:
        self._buffer = deque(maxlen=self.n_step)

    def push(self, step):
        """Adds a step (a Step), dropping the oldest one when full."""
        self._buffer.append(step)

    def get_n_step_transition(self):
        """
        Transition starting at the oldest step in the buffer, with the discounted
        rewards of up to n steps.
        The window stops at the first step that ends its episode (done), and the
        transition keeps that step's next observation and terminal flag, so it is
        bootstrapped unless the episode really terminated.

        Works per env for vectorized environments.
        """
        first = self._buffer[0]
        # Envs whose episode has not ended yet inside the window:
        alive = np.ones(np.shape(first.done), dtype=bool)
        reward = np.zeros(alive.shape)
        n_steps = np.zeros(alive.shape)
        next_obs = np.array(first.next_observation)
        done = np.zeros(alive.shape)
        terminal = np.zeros(alive.shape)

        for step in self._buffer:
            reward = reward + alive * self.gamma**n_steps * np.array(step.reward)
            n_steps = n_steps + alive
            # Broadcast the env mask over the observation dimensions:
            obs_alive = alive.reshape(alive.shape + (1,) * (next_obs.ndim - alive.ndim))
            next_obs = np.where(obs_alive, step.next_observation, next_obs)
            done = np.where(alive, step.done, done)
            terminal = np.where(alive, step.terminal, terminal)
            # Steps after the end of the episode belong to another one:
            alive = alive & np.logical_not(step.done)

        n_step_transition = {
            "observation": np.array(first.observation),
            "action": np.array(first.action),
            "reward": reward,
            "next_observation": next_obs,
            "done": done,
            "terminal": terminal,
            "action_mask": np.array(first.action_mask),
            "gamma": self.gamma**n_steps,
        }
        # The episode step of the transition, when given (of its first step):
        if first.t is not None:
            n_step_transition["t"] = np.array(first.t)
        return n_step_transition

    def __len__(self):
        return len(self._buffer)
