import random
import warnings
from collections import OrderedDict, deque
from itertools import chain

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from rl_agents.common.transitions import BATCH_FIELDS, Batch
from rl_agents.common.utils import (
    get_action_dim,
    get_one_hot_offsets,
    format_obs,
    get_obs_dtype,
    get_obs_shape,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ################################################################## #
#                          Recurrent Buffer                          #
# ################################################################## #


class RecOnPolicyBuffer:
    """
    Rollout buffer for recurrent on-policy agents (PPO, A2C), with vectorized
    environments.

    Stores the steps since the last reset with the hidden states used to act
    on them. On sample, computes the returns (Monte Carlo or GAE) per env,
    splits the steps into episodes and then into sequences of sequence_length
    (-1: whole episodes), and pads them into a [batch, seq_len, dim] batch with
    traj_masks marking the real steps and the initial hidden states h_actor and
    h_critic of each sequence.

    Built from an EnvSpec (the spaces of a single env and the number of envs,
    as for the agents).
    """

    def __init__(
        self,
        spec,
        capacity=int(1e4),
        gamma=0.9,
        gae=False,
        gae_lmb=0.5,
        standardize_rewards=False,
        shuffle=False,
        sequence_length=-1,
        **kwargs,
    ):
        self.gamma = gamma
        self.gae = gae
        self.gae_lmb = gae_lmb
        self.standardize_rewards = standardize_rewards
        self.shuffle = shuffle
        self.sequence_length = sequence_length

        # Spaces of a single env and number of envs (1 if not a vector env):
        observation_space = spec.observation_space
        action_space = spec.action_space
        num_envs = spec.num_envs
        self.is_vector_env = num_envs is not None
        self.num_envs = num_envs or 1

        # Dimensions (capacity is shared by the envs):
        self.capacity = capacity // self.num_envs
        # Start of each one-hot part of the actions (Discrete and MultiDiscrete
        # sub-spaces, also inside Tuple spaces), for the padding:
        self.one_hot_offsets = get_one_hot_offsets(action_space)
        self.observation_space = observation_space
        obs_shape = get_obs_shape(observation_space)
        # Observations in their own dtype (e.g. uint8 images), cast on sample:
        obs_dtype = get_obs_dtype(observation_space)
        act_dim = get_action_dim(action_space)
        buff_dim = [self.capacity, self.num_envs]
        # Storage, [steps, num_envs, dim]:
        self._buffer = {
            "observations": np.zeros((*buff_dim, *obs_shape), dtype=obs_dtype),
            "actions": np.zeros((*buff_dim, act_dim), dtype=np.float32),
            "rewards": np.zeros(buff_dim, dtype=np.float32),
            "next_observations": np.zeros((*buff_dim, *obs_shape), dtype=obs_dtype),
            "dones": np.zeros(buff_dim, dtype=np.float32),
            "terminals": np.zeros(buff_dim, dtype=np.float32),
            "values": np.zeros(buff_dim, dtype=np.float32),
            # "traj_masks": np.zeros(buff_dim, dtype=np.float32),
            "next_values": np.zeros(buff_dim, dtype=np.float32),
            "action_masks": np.zeros((*buff_dim, act_dim), dtype=np.float32),
        }
        # Hidden states, allocated on the first push that has them (their
        # structure: a tensor, or a list or tuple of tensors, by key):
        self._hidden_types = {}
        self.idx = 0
        self.size = 0
        self.n_push = 0

    def reset(self):
        """Empties the buffer (call after each update)."""
        for k, v in self._buffer.items():
            v.fill(0)
        self.idx = 0
        self.size = 0
        self.n_push = 0

    def _add_reshape(self, k, idx, v):
        """Writes v (one entry per env) to step idx of field k."""
        if not isinstance(v, np.ndarray):
            v = np.array(v)
        self._buffer[k][idx] = v.reshape(self.num_envs, *self._buffer[k].shape[2:])

    def push(
        self,
        observation,
        action,
        reward,
        next_observation,
        done,
        value,
        next_value,
        hidden_actor=None,
        hidden_critic=None,
        terminal=None,
        action_mask=None,
        **kwargs,
    ):
        """
        Adds a step (single env, or one entry per env of a vector env) with
        the hidden states used to act on it. done = terminal or truncated ends
        the episode; terminal (defaults to done) means no bootstrap.
        """
        # Zero action mask if none is given:
        if action_mask is None:
            action_mask = np.zeros(
                [self.num_envs, *self._buffer["action_masks"].shape[2:]]
            )
        if terminal is None:
            terminal = done
        # Observations keep their shape (see get_obs_shape):
        observation = format_obs(observation, self.observation_space)
        next_observation = format_obs(next_observation, self.observation_space)
        self._add_reshape("observations", self.idx, observation)
        self._add_reshape("actions", self.idx, action)
        self._add_reshape("rewards", self.idx, reward)
        self._add_reshape("next_observations", self.idx, next_observation)
        self._add_reshape("dones", self.idx, done)
        self._add_reshape("values", self.idx, value)
        self._add_reshape("next_values", self.idx, next_value)
        self._add_reshape("terminals", self.idx, terminal)
        self._add_reshape("action_masks", self.idx, action_mask)

        # Hidden states (hx for GRU, hx and cx for LSTM):
        self._append_hidden("h_actor", hidden_actor)
        self._append_hidden("h_critic", hidden_critic)

        # Move the pointer:
        self.last_idx = self.idx
        self.idx += 1
        self.idx = 0 if self.idx >= self.capacity else self.idx
        self.size = min(self.size + 1, self.capacity)
        self.n_push += 1
        if self.n_push > self.capacity:
            warnings.warn("Rewriting into buffer, this may break temporal correlation")

    def _append_hidden(self, key, value):
        """
        Stores a hidden state: a tensor [n_layers, num_envs, hidden] (batch on
        dimension 1), or a list or tuple of them (e.g. LSTM [hx, cx]), each
        part as key_0, key_1, ... [steps, num_envs, n_layers, hidden]. The
        storage is allocated on the first push with one; a None hidden state
        keeps the zeros.
        """
        if value is None:
            return
        is_tensor = not isinstance(value, (list, tuple))
        parts = [value] if is_tensor else list(value)
        if key not in self._hidden_types:
            self._hidden_types[key] = None if is_tensor else type(value)
            for i, part in enumerate(parts):
                shape = (self.capacity, self.num_envs, part.shape[0], *part.shape[2:])
                self._buffer[f"{key}_{i}"] = np.zeros(shape, dtype=np.float32)
        for i, part in enumerate(parts):
            part = part.detach().cpu().numpy().swapaxes(0, 1)
            self._buffer[f"{key}_{i}"][self.idx] = part

    def truncate_into_episodes(self, buffer):
        """
        Splits the flattened [num_envs * steps, dim] tensors into episodes,
        after each done, before they are split into sequences.

        Sequences could also be built while pushing, but that would not handle
        whole episodes of different lengths without a max_ep_len parameter.
        """
        episode_starts = torch.nonzero(buffer["dones"].flatten()).flatten() + 1

        # Split each tensor into a list of episodes:
        for k, v in buffer.items():
            t_list = torch.tensor_split(v, episode_starts, dim=0)
            # Drop the empty last split (when the last step ends an episode):
            buffer[k] = t_list if t_list[-1].numel() > 0 else t_list[:-1]

        return buffer

    def truncate_into_sequences(self, buffer):
        """
        Splits each episode into sequences of sequence_length (the last one
        may be shorter). With sequence_length=-1, episodes are kept whole.
        """
        if self.sequence_length > 0:
            for k, v in buffer.items():
                # Split every episode and flatten into one list of sequences:
                buffer[k] = list(
                    chain.from_iterable(
                        [torch.split(ts, self.sequence_length) for ts in v]
                    )
                )
        return buffer

    def sample(self):
        """
        Batch of padded sequences [batch, seq_len, dim] with their returns,
        advantages, traj_masks and initial hidden states (see the class
        docstring).
        """
        # The last step ends its episode here (bootstrapped unless terminal):
        self._buffer["dones"][self.last_idx] = 1
        # Tensors are [steps, num_envs, dim]:
        buffer = {
            k: self._create_tensor(v[: self.size], 3) for k, v in self._buffer.items()
        }

        # All steps are real before padding:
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

        # Merge the steps and envs dimensions, env by env:
        buffer.update({k: self._reshape_tensor(v) for k, v in buffer.items()})
        # Split into episodes and then into sequences:
        buffer = self.truncate_into_episodes(buffer)
        buffer = self.truncate_into_sequences(buffer)

        # Check if needs to shuffle and shuffle the sequences:
        if self.shuffle:
            idxs = torch.randperm(len(buffer["rewards"])).tolist()
            buffer = {k: [v[i] for i in idxs] for k, v in buffer.items()}

        # Create full batch of trajectories:
        all_data = {k: v for k, v in buffer.items() if k in BATCH_FIELDS}
        # Create Batch by padding trajectories, with their initial hidden states:
        batch = Batch(
            **{k: pad_sequence(v, batch_first=True) for k, v in all_data.items() if v},
            h_actor=self._initial_hidden(buffer, "h_actor"),
            h_critic=self._initial_hidden(buffer, "h_critic"),
        )

        # Padded steps get a valid one-hot action (the first of each sub-space):
        self._pad_one_hot_actions(batch)
        return batch

    def _initial_hidden(self, buffer, key):
        """
        Hidden state at the first step of each sequence, ready for the models,
        in the structure it was pushed with: [n_layers, batch, hidden], or a
        list or tuple of them (e.g. LSTM [hx, cx]). None if none was pushed.
        """
        if key not in self._hidden_types:
            return None
        hidden_type = self._hidden_types[key]
        n_parts = 1 if hidden_type is None else len(
            [k for k in buffer if k.startswith(key + "_")]
        )
        parts = [
            torch.stack([seq[0] for seq in buffer[f"{key}_{i}"]]).swapaxes(0, 1)
            for i in range(n_parts)
        ]
        return parts[0] if hidden_type is None else hidden_type(parts)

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
        tensor = torch.tensor(a, requires_grad=False, dtype=torch.float, device=DEVICE)
        while len(tensor.size()) < ensure_dim:
            tensor = tensor.unsqueeze(-1)
        return tensor

    @staticmethod
    def _standardize_value(vector):
        vec = np.array(vector)
        return (vec - vec.mean()) / vec.std()

    def _pad_one_hot_actions(self, batch):
        """
        Sets the one-hot parts of the actions of the padded steps (traj_masks
        0), zeros after padding, to the first action of each sub-space, so
        every action is valid for the space (OneHotCategorical rejects zero
        vectors). Their log probabilities are masked out by traj_masks.
        """
        padded = batch.traj_masks[..., 0] == 0
        for offset in self.one_hot_offsets:
            batch.actions[..., int(offset)][padded] = 1.0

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

    @staticmethod
    def _reshape_tensor(a):
        # # first a check to ensure it follow steps_dim, envs_dim and obs_dim:
        # a = self._correct_dimension(a)
        # swap step dim with env dim so it is
        # a[env][step] instead of a[step][env]
        tensor = a.swapaxes(0, 1)
        # Then, merge these two dimension in order to leave just the OBS_DIM
        tensor = tensor.reshape((-1,) + tensor.shape[2:])
        return tensor
