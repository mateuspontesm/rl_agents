from collections import deque

import numpy as np
import torch

from rl_agents.buffers.nstep import NStepHandler
from rl_agents.common.transitions import Batch, Step
from rl_agents.common.utils import (
    format_obs,
    get_action_dim,
    get_obs_dtype,
    get_obs_shape,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
Replay buffer of fixed-length sequences for recurrent off-policy agents.

Transitions are stored one per row, with n-step returns and vectorized
environments: each push writes one row per env, and the rows wrap around after
the demonstrations, which are kept at the start of the buffer and never
overwritten. Each row also keeps the episode it belongs to, its step in that
episode and, when pushed, the recurrent hidden states used to act on its
observation.

A sample is a window of `sequence_length` consecutive steps of one episode,
around a uniformly sampled row. A window that would run past the last stored
step of its episode is moved back so it ends there, so it is only shorter
(and right-padded, traj_masks 0) when the episode has fewer steps in the buffer.

With sequence_length=-1 a sample is a whole episode instead, from its first
step to its last stored one, padded to the longest episode in the batch.
The initial hidden state of each window is the stored one ("stored state").

Rows without a stored hidden state (demonstrations, or pushes without hidden) 
return zeros as the initial hidden state.
"""


class RecReplayBuffer:
    """
    Sequence replay buffer for recurrent off-policy agents (see the module
    docstring): stored-state windows of sequence_length steps, or whole
    episodes with sequence_length=-1.

    Built from an EnvSpec (the spaces of a single env and the number of envs,
    as for the agents).
    """

    def __init__(
        self,
        spec,
        capacity=int(1e5),
        sequence_length=3,
        demos=None,
        n_step=1,
        gamma=0.99,
        **kwargs,
    ):
        # Check the sequence length:
        if sequence_length < 1 and sequence_length != -1:
            raise ValueError(
                "sequence_length must be at least 1, or -1 for whole episodes."
            )

        # Save main parameters:
        self.capacity = capacity
        self.sequence_length = sequence_length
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

        # Episode id and step in the episode of each row (-1: never written):
        self.ep_ids = np.full(capacity, -1, dtype=np.int64)
        self.ep_steps = np.zeros(capacity, dtype=np.int64)
        # Hidden states per row, allocated on the first push that has them:
        self.hidden_buffs = {}
        self.hidden_valid = {}

        self.n_step_buffer = NStepHandler(n_step=n_step, gamma=gamma)
        # Same delay as the n-step handler, so each row gets the episode info
        # and hidden state of its first step:
        self._pending = deque(maxlen=n_step)

        # Demonstrations occupy [0, n_demos) and are never overwritten:
        if demos is None:
            demos = []
        if len(demos) > self.capacity - self.num_envs:
            raise ValueError(
                f"{len(demos)} demonstrations do not fit in a buffer of capacity "
                f"{self.capacity} with {self.num_envs} env(s); leave room for online data."
            )
        self._next_ep_id = 0
        self.n_demos = self._load_demos(demos) if len(demos) > 0 else 0
        self.length = self.n_demos
        self.idx = self.n_demos

        # Episode id and step of the current transition of each env:
        self._env_ep_ids = self._next_ep_id + np.arange(self.num_envs)
        self._next_ep_id += self.num_envs
        self._env_ep_steps = np.zeros(self.num_envs, dtype=np.int64)

    def _load_demos(self, demos):
        """
        Stores the demonstrations at the start of the buffer, using the same
        n-step processing as online transitions. Episodes are split where the
        `ep` field changes or after a done. Returns the number stored.
        """
        handler = NStepHandler(n_step=self.n_step, gamma=self.gamma)
        ep_ids, ep_steps = [], []
        ep_id, ep_step, prev_ep, prev_done = -1, 0, None, True
        n_stored = 0
        for obs, action, reward, next_obs, done, action_mask, ep in demos:
            obs = format_obs(obs, self.observation_space)
            next_obs = format_obs(next_obs, self.observation_space)
            if prev_done or ep != prev_ep:
                ep_id += 1
                ep_step = 0
            ep_ids.append(ep_id)
            ep_steps.append(ep_step)
            ep_step += 1
            prev_ep, prev_done = ep, bool(np.any(done))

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
            # The n-step transition starting at demo k goes to row k:
            self._write(
                [n_stored],
                handler.get_n_step_transition(),
                ep_ids[n_stored],
                ep_steps[n_stored],
            )
            n_stored += 1
        self._next_ep_id = ep_id + 1
        return n_stored

    def push(
        self,
        observation,
        action,
        reward,
        next_observation,
        done,
        terminal=None,
        action_mask=None,
        hidden_actor=None,
        hidden_critic=None,
        **kwargs,
    ):
        """
        Adds a step (single env, or one entry per env of a vector env) with
        the hidden states used to act on it. done = terminal or truncated ends
        the episode; terminal (defaults to done) means no bootstrap. Returns
        the rows written, or False while the n-step handler is filling up.
        """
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
        )
        self.n_step_buffer.push(step)
        # Episode info and hidden states, written with the n-step transition:
        self._pending.append(
            {
                "ep_id": self._env_ep_ids.copy(),
                "ep_step": self._env_ep_steps.copy(),
                "h_actor": self._hidden_to_numpy(hidden_actor),
                "h_critic": self._hidden_to_numpy(hidden_critic),
            }
        )

        # Advance each env, starting a new episode where this one ended
        # (done or terminal, whichever convention the caller uses):
        ended = np.logical_or(
            np.asarray(done, dtype=bool), np.asarray(terminal, dtype=bool)
        ).reshape(self.num_envs)
        self._env_ep_steps += 1
        n_ended = int(ended.sum())
        self._env_ep_ids[ended] = self._next_ep_id + np.arange(n_ended)
        self._next_ep_id += n_ended
        self._env_ep_steps[ended] = 0

        # Wait until the handler has n steps:
        if len(self.n_step_buffer) < self.n_step:
            return False

        idxs = self._next_idxs()
        first = self._pending[0]
        self._write(
            idxs,
            self.n_step_buffer.get_n_step_transition(),
            first["ep_id"],
            first["ep_step"],
            {"h_actor": first["h_actor"], "h_critic": first["h_critic"]},
        )
        return idxs.tolist()

    def _next_idxs(self):
        """
        Rows for the next push (one per env) and move the pointer, wrapping
        around after the demonstrations.
        """
        region = self.capacity - self.n_demos
        idxs = (
            self.n_demos + (self.idx - self.n_demos + np.arange(self.num_envs)) % region
        )
        self.idx = self.n_demos + (self.idx - self.n_demos + self.num_envs) % region
        self.length = min(self.length + self.num_envs, self.capacity)
        return idxs

    def _write(self, idxs, n_step_transition, ep_ids, ep_steps, hidden=None):
        for k, v in n_step_transition.items():
            self._buffer[k][idxs] = v.reshape(len(idxs), *self._buffer[k].shape[1:])
        self.ep_ids[idxs] = ep_ids
        self.ep_steps[idxs] = ep_steps
        for key in ("h_actor", "h_critic"):
            self._write_hidden(key, idxs, (hidden or {}).get(key))

    @staticmethod
    def _hidden_to_numpy(hidden):
        """
        Hidden state [n_layers, n_envs, hidden] (GRU) or a list [hx, cx] (LSTM)
        to a list of numpy arrays [n_envs, n_layers, hidden].
        """
        if hidden is None:
            return None
        parts = hidden if isinstance(hidden, (list, tuple)) else [hidden]
        out = []
        for h in parts:
            if hasattr(h, "detach"):
                h = h.detach().cpu().numpy()
            out.append(np.swapaxes(np.asarray(h, dtype=np.float32), 0, 1))
        return out

    def _write_hidden(self, key, idxs, parts):
        if parts is None:
            # Rows overwritten without a hidden state must not keep an old one:
            if key in self.hidden_valid:
                self.hidden_valid[key][idxs] = False
            return
        if key not in self.hidden_valid:
            self.hidden_valid[key] = np.zeros(self.capacity, dtype=bool)
            for name, h in zip(("_hx", "_cx"), parts):
                self.hidden_buffs[key + name] = np.zeros(
                    (self.capacity, *h.shape[1:]), dtype=np.float32
                )
        for name, h in zip(("_hx", "_cx"), parts):
            self.hidden_buffs[key + name][idxs] = h
        self.hidden_valid[key][idxs] = True

    def _rows_at(self, rows, offsets):
        """
        Rows `offsets` steps after (negative: before) `rows` in the same env, and
        whether they hold that step of the same episode. rows: [B], offsets:
        [K] or [B, K]; both outputs are [B, K].
        """
        rows = rows[:, None]
        # Demos are stored one step per row; online rows advance num_envs rows
        # per step and wrap around after the demos:
        demo_rows = rows + offsets
        region = self.capacity - self.n_demos
        online_rows = (
            self.n_demos + (rows - self.n_demos + offsets * self.num_envs) % region
        )
        is_demo = rows < self.n_demos
        in_range = ~is_demo | ((demo_rows >= 0) & (demo_rows < self.n_demos))
        other = np.where(is_demo, demo_rows, online_rows)
        other = np.where(in_range, other, rows)
        valid = (
            in_range
            & (self.ep_ids[other] == self.ep_ids[rows])
            & (self.ep_steps[other] == self.ep_steps[rows] + offsets)
        )
        return other, valid

    def _windows(self, starts):
        """
        Rows [B, T] of the windows for `starts` and the mask of real steps.
        """
        if self.sequence_length > 0:
            T = self.sequence_length
            # Steps of the episode stored from each start on, and before it:
            _, fwd = self._rows_at(starts, np.arange(T))
            n_fwd = np.cumprod(fwd, axis=1).sum(axis=1)
            _, bwd = self._rows_at(starts, -np.arange(1, T))
            n_bwd = np.cumprod(bwd, axis=1).sum(axis=1)
            # Move cut windows back so they end at the last stored step:
            shift = np.minimum(T - n_fwd, n_bwd)
        else:
            # Whole episodes: extend in blocks until every episode has ended.
            n_fwd = np.zeros(len(starts), dtype=np.int64)
            T, block = 0, 128
            while True:
                _, ok = self._rows_at(starts, T + np.arange(block))
                running = n_fwd == T
                n_fwd += running * np.cumprod(ok, axis=1).sum(axis=1)
                T += block
                if not np.any(n_fwd == T):
                    break
            T = int(n_fwd.max())
            shift = np.zeros(len(starts), dtype=np.int64)
        lengths = n_fwd + shift
        rows, _ = self._rows_at(starts, np.arange(T) - shift[:, None])
        filled = np.arange(T) < lengths[:, None]
        # Padding points at row 0 and is zeroed when gathered:
        return np.where(filled, rows, 0), filled

    def sample_from_idxs(self, idxs, weights=None):
        """
        Batch of the windows around the rows idxs, as [batch, seq_len, dim]
        tensors with traj_masks marking the real steps, and the initial hidden
        states h_actor and h_critic (None if never pushed).
        """
        rows, filled = self._windows(np.asarray(idxs, dtype=np.int64))
        batch_size = len(rows)

        def gather(key):
            out = self._buffer[key][rows]
            return out * filled.reshape(filled.shape + (1,) * (out.ndim - 2))

        if weights is None:
            weights = np.ones(batch_size, dtype=np.float32)
        weights = np.asarray(weights, dtype=np.float32).reshape(batch_size, 1, 1)

        batch = Batch(
            observations=self._create_tensor(gather("observation"), 3),
            actions=self._create_tensor(gather("action"), 3),
            rewards=self._create_tensor(gather("reward"), 3),
            next_observations=self._create_tensor(gather("next_observation"), 3),
            dones=self._create_tensor(gather("done"), 3),
            terminals=self._create_tensor(gather("terminal"), 3),
            gammas=self._create_tensor(gather("gamma"), 3),
            action_masks=self._create_tensor(gather("action_mask"), 3),
            traj_masks=self._create_tensor(filled.astype(np.float32), 3),
            weights=self._create_tensor(weights, 3),
            **self._initial_hidden(rows[:, 0]),
        )
        return batch

    def _initial_hidden(self, start_rows):
        """
        Hidden states at the first row of each window, ready for the models:
        [n_layers, batch, hidden] for GRU or [hx, cx] for LSTM.
        Rows without a stored hidden state give zeros.
        """
        out = {}
        for key, valid in self.hidden_valid.items():
            ok = valid[start_rows].reshape(-1, 1, 1)
            h = [
                self._create_tensor(
                    np.swapaxes(self.hidden_buffs[key + name][start_rows] * ok, 0, 1),
                    3,
                )
                for name in ("_hx", "_cx")
                if key + name in self.hidden_buffs
            ]
            out[key] = h if len(h) == 2 else h[0]
        return out

    def sample(self, batch_size):
        """
        Uniformly sampled batch of batch_size windows (rows without repeats),
        or of whole episodes (with repeats if fewer are stored).
        """
        if self.sequence_length > 0:
            idxs = np.random.choice(len(self), size=batch_size, replace=False)
        else:
            # Whole episodes start at the first step of an episode still stored:
            firsts = np.flatnonzero(self.ep_steps[: len(self)] == 0)
            idxs = np.random.choice(
                firsts, size=batch_size, replace=len(firsts) < batch_size
            )
        return self.sample_from_idxs(idxs)

    @staticmethod
    def _create_tensor(a, ensure_dim):
        tensor = torch.tensor(a, requires_grad=False, dtype=torch.float, device=DEVICE)
        while len(tensor.size()) < ensure_dim:
            tensor = tensor.unsqueeze(-1)
        return tensor

    def __len__(self):
        return self.length
