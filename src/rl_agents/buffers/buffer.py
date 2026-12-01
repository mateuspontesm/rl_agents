import random
from collections import OrderedDict, deque

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from rl_agents.common.transitions import BATCH_FIELDS, Batch
from rl_agents.common.utils import format_obs

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class OnPolicyBuffer:
    """
    Rollout buffer for feedforward on-policy agents (PPO, A2C), with vectorized
    environments.

    Stores the steps since the last reset and, on sample, computes the returns
    (Monte Carlo or GAE) per env and merges them into a [steps * num_envs, dim]
    batch (observations [steps * num_envs, *obs_shape], see get_obs_shape). Truncated episodes (done but not terminal) and the last stored step
    bootstrap from next_value.

    Built from an EnvSpec (the spaces of a single env and the number of envs,
    as for the agents).
    """

    def __init__(
        self,
        spec,
        gamma=0.9,
        gae=False,
        gae_lmb=0.5,
        standardize_rewards=False,
        shuffle=False,
        **kwargs,
    ):
        self.gamma = gamma
        self.gae = gae
        self.gae_lmb = gae_lmb
        self.standardize_rewards = standardize_rewards
        self.shuffle = shuffle

        # Number of envs (1 if not a vector env):
        observation_space = spec.observation_space
        num_envs = spec.num_envs
        self.observation_space = observation_space
        self.num_envs = num_envs or 1

        # Fields stored on push (traj_masks, returns and advantages are
        # computed on sample):
        self._input_keys = [
            "observations",
            "actions",
            "rewards",
            "next_observations",
            "dones",
            "terminals",
            "action_masks",
            "values",
            "next_values",
        ]
        self.reset()

    def reset(self):
        """Empties the buffer (call after each update)."""
        self._buffer = {k: [] for k in self._input_keys}
        self.size = 0

    def push(
        self,
        observation,
        action,
        reward,
        next_observation,
        done,
        value,
        next_value,
        terminal=None,
        action_mask=None,
        **kwargs,
    ):
        """
        Adds a step (single env, or one entry per env of a vector env).
        done = terminal or truncated ends the episode; terminal (defaults to
        done) means no bootstrap.
        """
        if terminal is None:
            terminal = done
        # Observations keep their shape and dtype, [num_envs, *obs_shape]:
        self._buffer["observations"].append(
            format_obs(observation, self.observation_space)
        )
        self._buffer["actions"].append(action)
        self._buffer["rewards"].append(reward)
        self._buffer["next_observations"].append(
            format_obs(next_observation, self.observation_space)
        )
        self._buffer["dones"].append(done)
        self._buffer["values"].append(value)
        self._buffer["next_values"].append(next_value)
        self._buffer["terminals"].append(terminal)

        if action_mask is None:
            self._buffer["action_masks"].append(np.zeros(self.num_envs))
        else:
            self._buffer["action_masks"].append(action_mask)
        self.size += 1

    def sample(self):
        """
        Batch of all stored steps with their returns and advantages, as
        [steps * num_envs, dim] tensors (env by env, in time order).
        """
        # Tensors are [steps, num_envs, dim]:
        buffer = {
            k: self._create_tensor(np.array(v), 3) for k, v in self._buffer.items() if v
        }
        # Since we are sampling, the last transition added ends its episode
        # (a truncation, bootstrapped from next_value, unless it is terminal):
        buffer["dones"][-1] = 1
        # All steps are real (no padding):
        buffer["traj_masks"] = torch.ones_like(buffer["dones"])
        # Optional reward standardization:
        if self.standardize_rewards:
            buffer["rewards"] = self._standardize_value(buffer["rewards"])

        # Returns and advantages (bootstrapping from next_values on truncations):
        with torch.no_grad():
            if self.gae:
                buffer["advantages"] = self.calculate_advantages(buffer)
                buffer["returns"] = buffer["advantages"] + buffer["values"]
            else:
                buffer["returns"] = self.calculate_returns(buffer)
                buffer["advantages"] = buffer["returns"] - buffer["values"]

        # Merge the steps and envs dimensions:
        batch = {
            k: self._reshape_tensor(v)
            for k, v in buffer.items()
            if v is not None and k in BATCH_FIELDS
        }

        # Shuffle the samples (all fields alike):
        if self.shuffle:
            idxs = torch.randperm(batch["rewards"].shape[0])
            batch = {k: v[idxs] for k, v in batch.items()}
        return Batch(**batch)

    def __len__(self):
        return self.size

    def calculate_returns(self, buffer):
        """
        Discounted Monte Carlo returns, cut at each done and bootstrapped from
        next_value on truncations (done but not terminal).
        """
        # Truncations: the episode ended (done) without a terminal state:
        truncated = torch.logical_and(
            buffer["dones"], torch.logical_not(buffer["terminals"])
        ).int()

        # Bootstrap truncations by adding gamma * next_value to their reward
        # (https://github.com/DLR-RM/stable-baselines3/issues/633):
        rewards = buffer["rewards"] + self.gamma * (truncated) * buffer["next_values"]
        returns = torch.zeros_like(rewards)

        # The last step is always marked done in sample, so it is bootstrapped above:
        returns[-1] = rewards[-1]

        for step in reversed(range(len(returns) - 1)):
            returns[step] = (
                rewards[step]
                + self.gamma * (1 - buffer["dones"][step]) * returns[step + 1]
            )
        return returns

    def calculate_advantages(self, buffer):
        """
        GAE advantages (https://arxiv.org/abs/1506.02438), cut at each done and
        bootstrapped from next_value on truncations (done but not terminal).
        """
        # Truncations: the episode ended (done) without a terminal state:
        truncated = torch.logical_and(
            buffer["dones"], torch.logical_not(buffer["terminals"])
        ).int()

        # Bootstrap truncations by adding gamma * next_value to their reward:
        rewards = buffer["rewards"] + self.gamma * (truncated) * buffer["next_values"]

        td_errors = (
            rewards
            + self.gamma * (1 - buffer["dones"]) * buffer["next_values"]
            - buffer["values"]
        )
        advantages = torch.zeros_like(td_errors)
        advantages[-1] = td_errors[-1]
        for step in reversed(range(len(td_errors) - 1)):
            advantages[step] = td_errors[step] + (
                self.gamma
                * self.gae_lmb
                * advantages[step + 1]
                * (1 - buffer["dones"][step])
            )
        return advantages

    @staticmethod
    def _create_tensor(a, ensure_dim):
        """Float tensor on DEVICE with at least ensure_dim dimensions."""
        tensor = torch.tensor(a, requires_grad=False, dtype=torch.float, device=DEVICE)
        while len(tensor.size()) < ensure_dim:
            tensor = tensor.unsqueeze(-1)
        return tensor

    def _correct_dimension(self, a):
        """
        Check dimension of output tensor and correct it if the obs_dim and env_dim is wrong (happens when using a single environment instead of vectorized environments).
        """

        # Check dimension:
        if a.shape[1] == self.num_envs:
            # keep tensor:
            output = a
        else:
            # swap obs_dim and env_dim:
            output = a.swapaxes(1, 2)
        return output

    def _reshape_tensor(self, a):
        """[steps, num_envs, dim] -> [num_envs * steps, dim], env by env."""
        # Ensure the [steps, num_envs, dim] layout:
        a = self._correct_dimension(a)
        # [steps, num_envs] -> [num_envs, steps]:
        tensor = a.swapaxes(0, 1)
        # Merge the envs and steps dimensions:
        tensor = tensor.reshape((-1,) + tensor.shape[2:])
        return tensor

    @staticmethod
    def _standardize_value(vector):
        vec = vector
        return (vec - vec.mean()) / (vec.std() + 1e-8)

