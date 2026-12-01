import numpy as np
import torch

from rl_agents.common.transitions import SequenceBatch
from rl_agents.common.utils import (
    format_obs,
    get_action_dim,
    get_obs_dtype,
    get_obs_shape,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SequenceReplayBuffer:
    """
    Replay buffer of world-model agents (Dreamer): one row per observation,
    with what led to it, (obs_t, a_{t-1}, r_{t-1}, is_first_t, is_terminal_t),
    so each observation is stored once (the transitions of ReplayBuffer and
    RecReplayBuffer store it twice, as s and s'). An episode starts with
    add(obs_0, is_first=True) (no action, no reward), then every step adds
    add(next_obs, action, reward, is_terminal=terminal):

        buffer.add(obs, is_first=True)
        action = ...
        next_obs, reward, terminal, truncated, _ = env.step(...)
        buffer.add(next_obs, action, reward, is_terminal=terminal)

    A truncated episode needs nothing more: the next episode's first row
    (is_first) ends it. Observations keep their shape and dtype in storage
    (uint8 images stay uint8, as the other buffers) and are cast to float when
    sampling; actions are in the agents' format (see action_to_env).

    sample(batch_size, length) returns a SequenceBatch of chunks of `length`
    consecutive rows. Chunks may cross episode boundaries (is_first marks
    where the latent restarts, so every row is used and nothing is padded),
    never cross the write pointer (the newest and the oldest rows are not
    joined), and have is_first set at their first step, where the latent
    starts from zero.

    Built from an EnvSpec of a single env (vector envs are not supported
    yet: their rows would interleave). capacity counts rows (steps and
    episode starts).
    """

    def __init__(self, spec, capacity=int(1e6), device=DEVICE, **kwargs):
        if spec.num_envs is not None:
            raise ValueError(
                "SequenceReplayBuffer takes a single env (spec.num_envs is None) "
                "for now."
            )
        self.spec = spec
        self.observation_space = spec.observation_space
        self.capacity = int(capacity)
        self.device = device
        obs_shape = get_obs_shape(self.observation_space)
        obs_dtype = get_obs_dtype(self.observation_space)
        self.action_dim = get_action_dim(spec.action_space)
        self.observations = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.is_first = np.zeros((self.capacity, 1), dtype=np.float32)
        self.is_terminal = np.zeros((self.capacity, 1), dtype=np.float32)
        self.idx = 0
        self.full = False

    def __len__(self):
        """Number of rows stored."""
        return self.capacity if self.full else self.idx

    def add(self, observation, action=None, reward=0.0, is_first=False, is_terminal=False):
        """
        Adds a row: an episode's first observation (is_first=True, no action
        or reward), or the observation after a step with the action that led
        to it, its reward and whether it is terminal.
        """
        if is_first and action is not None:
            raise ValueError(
                "An episode's first row has no action: add(obs, is_first=True)."
            )
        if not is_first and action is None:
            raise ValueError(
                "Give the action that led to the observation (or is_first=True "
                "for an episode's first observation)."
            )
        if len(self) == 0 and not is_first:
            raise ValueError("The first row must start an episode (is_first=True).")
        i = self.idx
        self.observations[i] = format_obs(observation, self.observation_space)[0]
        self.actions[i] = 0.0 if action is None else np.reshape(action, -1)
        self.rewards[i] = 0.0 if is_first else reward
        self.is_first[i] = float(is_first)
        self.is_terminal[i] = float(is_terminal)
        self.idx = (i + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self, batch_size, length):
        """
        SequenceBatch of batch_size chunks of length consecutive rows, at
        uniformly sampled starts that keep the chunks off the write pointer.
        """
        if length > len(self):
            raise ValueError(
                f"Chunks of {length} rows need at least {length} rows stored, "
                f"not {len(self)}."
            )
        # Offsets from the oldest row (the write pointer when full), so that
        # a chunk ends at the newest row at the latest:
        offsets = np.random.randint(0, len(self) - length + 1, batch_size)
        oldest = self.idx if self.full else 0
        return self.sample_from_starts((oldest + offsets) % self.capacity, length)

    def sample_from_starts(self, starts, length):
        """
        SequenceBatch of the chunks of length rows from the rows starts (the
        caller keeps them off the write pointer; see sample).
        """
        idxs = (np.asarray(starts)[:, None] + np.arange(length)[None]) % self.capacity

        def tensor(x):
            return torch.as_tensor(x[idxs], dtype=torch.float32, device=self.device)

        is_first = tensor(self.is_first).clone()
        is_first[:, 0] = 1.0  # the latent starts from zero at the chunk start
        return SequenceBatch(
            observations=tensor(self.observations),
            actions=tensor(self.actions),
            rewards=tensor(self.rewards),
            is_first=is_first,
            is_terminal=tensor(self.is_terminal),
        )
