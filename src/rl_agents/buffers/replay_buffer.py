import random
from collections import OrderedDict, deque

import numpy as np
import torch

from rl_agents.buffers.nstep import NStepHandler
from rl_agents.buffers.segment_tree import MinSegmentTree, SumSegmentTree
from rl_agents.common.transitions import Batch, Step
from rl_agents.common.utils import (
    format_obs,
    get_action_dim,
    get_obs_dtype,
    get_obs_shape,
    get_space_type,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
Based on the buffers of rl_algorithms.
Refer to:  https://github.com/medipixel/rl_algorithms/blob/master/rl_algorithms/common/buffer/
"""


class ReplayBuffer:
    """
    Replay buffer of single transitions for off-policy agents, with n-step
    returns and vectorized environments.

    Each push writes one row per env (once the n-step handler is full). Rows
    wrap around after the demonstrations, which are kept at the start of the
    buffer and never overwritten; capacity includes them. Each row stores the
    n-step reward, the next observation n steps ahead and its discount
    gamma**n (fewer steps when the episode ended first).

    Built from an EnvSpec (the spaces of a single env and the number of envs,
    as for the agents).
    """

    def __init__(
        self,
        spec,
        capacity=int(1e4),
        demos=None,
        n_step=1,
        gamma=0.99,
        **kwargs,
    ):
        # Save main parameters:
        self.capacity = capacity
        self.n_step = n_step
        self.gamma = gamma
        # Spaces of a single env and number of envs (1 if not a vector env):
        observation_space = spec.observation_space
        action_space = spec.action_space
        num_envs = spec.num_envs
        self.num_envs = num_envs or 1

        # Get dimensions:
        # Observations keep their shape (see get_obs_shape):
        self.observation_space = observation_space
        obs_shape = get_obs_shape(observation_space)
        act_dim = get_action_dim(action_space)

        # Storage, one row per transition (keys as in the n-step transitions):
        sample_dimension = {
            "observation": (self.capacity, *obs_shape),
            "next_observation": (self.capacity, *obs_shape),
            "action": (self.capacity, act_dim),
            "reward": (self.capacity,),
            "done": (self.capacity,),
            "terminal": (self.capacity,),
            "action_mask": (self.capacity, act_dim),
            "gamma": (self.capacity,),
        }
        # Observations in their own dtype (e.g. uint8 images), cast on sample:
        obs_dtype = get_obs_dtype(observation_space)
        self._buffer = {
            k: np.zeros(v, dtype=obs_dtype if "observation" in k else np.float32)
            for k, v in sample_dimension.items()
        }
        # Builds the n-step transitions, per env, before they are stored:
        self.n_step_buffer = NStepHandler(n_step=n_step, gamma=gamma)

        if demos is None:
            demos = []
        if len(demos) > self.capacity - self.num_envs:
            raise ValueError(
                f"{len(demos)} demonstrations do not fit in a buffer of capacity "
                f"{self.capacity} with {self.num_envs} env(s); leave room for online data."
            )
        # Demos occupy [0, n_demos) and are never overwritten:
        self.n_demos = self._load_demos(demos) if len(demos) > 0 else 0
        self.length = self.n_demos
        self.idx = self.n_demos

    def _load_demos(self, demos):
        """
        Stores the demonstrations at the start of the buffer, using the same
        n-step processing as online transitions. Returns the number stored.
        """
        handler = NStepHandler(n_step=self.n_step, gamma=self.gamma)
        n_stored = 0
        for obs, action, reward, next_obs, done, action_mask, _ in demos:
            obs = format_obs(obs, self.observation_space)
            next_obs = format_obs(next_obs, self.observation_space)
            if action_mask is None:
                action_mask = np.zeros(self._buffer["action_mask"].shape[1])
            handler.push(
                Step(
                    observation=obs,
                    action=action,
                    reward=reward,
                    next_observation=next_obs,
                    done=done,
                    terminal=done,
                    action_mask=action_mask,
                )
            )
            if len(handler) < self.n_step:
                continue
            self._write([n_stored], handler.get_n_step_transition())
            n_stored += 1
        return n_stored

    def _write(self, idxs, n_step_transition):
        """Writes an n-step transition (one entry per env) to the rows idxs."""
        for k, v in n_step_transition.items():
            self._buffer[k][idxs] = v.reshape(len(idxs), *self._buffer[k].shape[1:])

    def _add_to_keepers(self, idx, n_step_transition):
        """
        Writes the n-step transition to the rows starting at idx (one per env)
        and returns them.
        """
        idxs = np.arange(self.num_envs) + idx
        # Wrap around past the end, skipping over the demonstrations:
        diff = self.capacity - (idx + self.num_envs)
        if diff < 0:
            idxs[diff:] = self.n_demos + np.arange(-diff)
        self._write(idxs, n_step_transition)
        return idxs.tolist()

    def push(
        self,
        observation,
        action,
        reward,
        next_observation,
        done,
        terminal=None,
        action_mask=None,
        t=None,
        **kwargs,
    ):
        """
        Adds a step (single env, or one entry per env of a vector env).
        done = terminal or truncated ends the episode; terminal (defaults to
        done) means no bootstrap. t, optional, is the step's index in its
        episode (sampled as batch.t; given from the first push on, or never).
        Returns the rows written, or False while the n-step handler is
        filling up.
        """
        # t is stored when given: its column is created at the first push with
        # t, then every push must give it:
        if t is not None and "t" not in self._buffer:
            if self.length > self.n_demos:
                raise ValueError("Give t from the first push on, or never.")
            self._buffer["t"] = np.zeros(self.capacity, dtype=np.float32)
        if (t is None) == ("t" in self._buffer):
            raise ValueError("Give t on every push, or never.")
        # Zero action mask if none is given:
        if action_mask is None:
            action_mask = np.zeros(
                [self.num_envs, self._buffer["action_mask"].shape[1]]
            )
        if terminal is None:
            terminal = done
        # Observations keep their shape, [num_envs, *obs_shape]:
        observation = format_obs(observation, self.observation_space)
        next_observation = format_obs(next_observation, self.observation_space)
        # Add the step to the n-step handler:
        step = Step(
            observation=observation,
            action=action,
            reward=reward,
            next_observation=next_observation,
            done=done,
            terminal=terminal,
            action_mask=action_mask,
            t=t,
        )
        self.n_step_buffer.push(step)

        # Wait until the handler has n steps:
        if len(self.n_step_buffer) < self.n_step:
            return False

        n_step_transition = self.n_step_buffer.get_n_step_transition()
        idxs = self._add_to_keepers(self.idx, n_step_transition)

        # Move the pointer, wrapping around after the demonstrations:
        self.idx += self.num_envs
        diff = self.capacity - self.idx
        self.idx = self.n_demos - diff if diff <= 0 else self.idx
        self.length = min(self.length + self.num_envs, self.capacity)
        return idxs

    def extend(self, transitions):
        # A set avoids repeating rows (only the last write to a row matters):
        output = set()
        for transition in transitions:
            idxs = self.push(transition)
            if idxs:
                output.update(idxs)

    def sample_from_idxs(self, idxs, weights=None):
        """
        Batch of the rows idxs, as [batch, dim] tensors. weights are the PER
        importance sampling weights (ones by default).
        """
        dones = self._create_tensor(self._buffer["done"][idxs], 2)
        traj_masks = torch.ones_like(dones)
        if weights is None:
            weights = torch.ones_like(dones)
        else:
            weights = self._create_tensor(weights, 2)

        batch = Batch(
            observations=self._create_tensor(self._buffer["observation"][idxs], 2),
            actions=self._create_tensor(self._buffer["action"][idxs], 2),
            rewards=self._create_tensor(self._buffer["reward"][idxs], 2),
            gammas=self._create_tensor(self._buffer["gamma"][idxs], 2),
            next_observations=self._create_tensor(
                self._buffer["next_observation"][idxs], 2
            ),
            action_masks=self._create_tensor(self._buffer["action_mask"][idxs], 2),
            terminals=self._create_tensor(self._buffer["terminal"][idxs], 2),
            dones=dones,
            traj_masks=traj_masks,
            weights=weights,
            t=(
                self._create_tensor(self._buffer["t"][idxs], 2)
                if "t" in self._buffer
                else None
            ),
        )

        return batch

    def sample(self, batch_size):
        """Uniformly sampled batch of batch_size transitions (no repeats)."""
        idxs = np.random.choice(len(self), size=batch_size, replace=False)
        return self.sample_from_idxs(idxs)

    @staticmethod
    def _create_tensor(a, ensure_dim):
        if a.dtype == np.dtype(object):
            a = np.vstack(a)
        tensor = torch.tensor(a, requires_grad=False, dtype=torch.float, device=DEVICE)
        if len(tensor.size()) < ensure_dim:
            tensor = tensor.unsqueeze(-1)
        return tensor

    def __len__(self):
        return self.length
