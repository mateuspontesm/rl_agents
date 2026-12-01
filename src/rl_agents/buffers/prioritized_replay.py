import gc
import random
from collections import OrderedDict, deque

import numpy as np
import torch

from rl_agents.buffers.segment_tree import MinSegmentTree, SumSegmentTree
from rl_agents.common.utils import (
    get_action_dim,
    get_flat_dim,
    get_space_type,
)


class PrioritizedReplayWrapper:
    """
    Proportional prioritized experience replay (https://arxiv.org/abs/1511.05952)
    around a ReplayBuffer, with sum and min segment trees over its rows.

    New transitions get the maximum priority so far. Demonstrations get an extra
    priority bonus epsilon_d (DQfD, https://arxiv.org/abs/1704.03732). beta is
    annealed with update_beta.
    """

    def __init__(
        self,
        base_buffer,
        beta_frames=None,
        alpha=0.6,
        epsilon_d=1.0,
        beta_initial=0.4,
        lambda_3=1.0,
        **kwargs,
    ):
        # Save main parameters:
        self.buffer = base_buffer
        self.alpha = alpha
        self.epsilon_d = epsilon_d
        self.lambda_3 = lambda_3
        self.beta_initial = beta_initial
        self.beta = beta_initial

        # Tree capacity (power of 2):
        tree_capacity = 1
        while tree_capacity < self.buffer.capacity:
            tree_capacity *= 2

        # Build trees:
        self.sum_tree = SumSegmentTree(tree_capacity)
        self.min_tree = MinSegmentTree(tree_capacity)
        self._max_priority = 1.0

        # Demonstrations start with the maximum priority:
        for ii in range(self.buffer.n_demos):
            self.sum_tree[ii] = self._max_priority**self.alpha
            self.min_tree[ii] = self._max_priority**self.alpha

    def push(
        self,
        observation,
        action,
        reward,
        next_observation,
        done,
        terminal=None,
        action_mask=None,
    ):
        """
        Adds a step to the buffer (see ReplayBuffer.push) and gives the rows
        written the maximum priority. Returns the rows, or False.
        """
        idxs = self.buffer.push(
            observation, action, reward, next_observation, done, terminal, action_mask
        )

        # New transitions get the maximum priority, on the rows written:
        if idxs:
            for idx in idxs:
                self.sum_tree[idx] = self._max_priority**self.alpha
                self.min_tree[idx] = self._max_priority**self.alpha

        return idxs

    def _sample_proportional_idxs(self, batch_size):
        """
        Stratified proportional sampling: one row per equal segment of the
        total priority.
        """
        idxs = []
        p_total = self.sum_tree.sum(0, len(self.buffer))
        segment = p_total / batch_size

        i = 0
        while len(idxs) < batch_size:
            a = segment * i
            b = segment * (i + 1)
            upperbound = random.uniform(a, b)
            idx = self.sum_tree.retrieve(upperbound)
            if idx >= len(self.buffer):
                print(
                    f"[WARNING] Index for sampling is out of range: {len(self.buffer)} <= {idx}"
                )
                continue
            idxs.append(idx)
            i += 1

        return idxs

    def update_beta(self, t, max_t):
        """Anneals beta linearly from beta_initial (t=0) to 1 (t=max_t)."""
        factor = t * (1.0 - self.beta_initial) / max_t
        self.beta = min(1.0, self.beta_initial + factor)

    def sample(self, batch_size):
        """
        Batch sampled proportionally to the priorities, with its importance
        sampling weights (normalized by the maximum weight). Returns the batch,
        its rows (for update_priorities) and the demo bonus of each row.
        """
        idxs = self._sample_proportional_idxs(batch_size)
        # Minimum priority gives the maximum weight:
        p_min = self.min_tree.min() / self.sum_tree.sum()
        max_weight = (p_min * len(self.buffer)) ** (-self.beta)

        # Importance sampling weights:
        weights_, eps_d = [], []
        for i in idxs:
            eps_d.append(self.epsilon_d if i < self.buffer.n_demos else 0.0)
            p_sample = self.sum_tree[i] / self.sum_tree.sum()
            weight = (p_sample * len(self.buffer)) ** (-self.beta)
            weights_.append(weight / max_weight)

        weights = np.array(weights_, dtype=np.float64)
        eps_d = np.array(eps_d)
        transitions = self.buffer.sample_from_idxs(idxs, weights)

        return transitions, idxs, eps_d

    def update_priorities(self, idxs, priorities):
        """Update priorities of sampled transitions."""
        assert len(idxs) == len(priorities)

        for idx, priority in zip(idxs, priorities):
            assert priority > 0
            assert 0 <= idx < len(self.buffer)
            self.sum_tree[idx] = priority**self.alpha
            self.min_tree[idx] = priority**self.alpha

            self._max_priority = max(self._max_priority, priority)

    def calc_priorities(self, td_error, eps_d=0):
        """Priority |td_error| + small constant + demo bonus."""
        new_prio = abs(td_error + 1e-5) + eps_d
        return new_prio

    def calc_priorities_1(self, td_error, policy_error=0, eps_d=0):
        """
        DDPGfD priority: td_error**2 + lambda_3 * policy_error**2 + small
        constant + demo bonus.
        """
        new_prio = td_error.pow(2)
        new_prio += self.lambda_3 * (policy_error**2)
        new_prio += 1e-5
        new_prio += eps_d
        return new_prio

    def __len__(self):
        return len(self.buffer)


class DoublePrioritizedReplayWrapper:
    """
    Prioritized replay with two independent sets of priorities over the same
    buffer (selected by idx in sample and update_priorities).
    """

    def __init__(
        self, base_buffer, beta_frames, alpha=0.6, epsilon_d=1.0, beta_initial=0.4
    ):
        # Save main parameters:
        self.buffer = base_buffer
        self.alpha = alpha
        self.epsilon_d = epsilon_d
        self.tree_idx = 0
        self.beta_initial = beta_initial
        self.beta_frames = beta_frames
        self.beta_counter = 1  # for the beta annealing
        self.sum_tree = []
        self.min_tree = []
        self._max_priority = []
        # Tree capacity (power of 2):
        tree_capacity = 1
        while tree_capacity < self.buffer.capacity:
            tree_capacity *= 2

        # Build trees:
        for ii in range(2):
            self.sum_tree.append(SumSegmentTree(tree_capacity))
            self.min_tree.append(MinSegmentTree(tree_capacity))
            self._max_priority.append(1.0)

        # Demonstrations start with the maximum priority:
        self.tree_idx = self.buffer.n_demos
        for ii in range(self.buffer.n_demos):
            for jj in range(2):
                self.sum_tree[jj][ii] = self._max_priority[jj] ** self.alpha
                self.min_tree[jj][ii] = self._max_priority[jj] ** self.alpha

    def push(self, obs_n, a_n, r_n, next_obs_n, done_n):
        n_step_transition = self.buffer.push(obs_n, a_n, r_n, next_obs_n, done_n)
        if n_step_transition:
            for jj in range(2):
                self.sum_tree[jj][self.tree_idx] = self._max_priority[jj] ** self.alpha
                self.min_tree[jj][self.tree_idx] = self._max_priority[jj] ** self.alpha

            self.tree_idx += 1
            if self.tree_idx % self.buffer.capacity == 0:
                self.tree_idx = self.buffer.n_demos

        return n_step_transition

    def _sample_proportional_idxs(self, batch_size, idx):
        idxs = []
        p_total = self.sum_tree[idx].sum(0, len(self.buffer))
        segment = p_total / batch_size

        i = 0
        while len(idxs) < batch_size:
            a = segment * i
            b = segment * (i + 1)
            upperbound = random.uniform(a, b)
            idx = self.sum_tree[idx].retrieve(upperbound)
            if idx > len(self.buffer):
                print(
                    f"[WARNING] Index for sampling is out of range: {len(self.buffer)} < {idx}"
                )
                continue
            idxs.append(idx)
            i += 1

        return idxs

    def _calculate_beta(self, frame_idx):
        return min(
            1.0,
            self.beta_initial
            + frame_idx * (1.0 - self.beta_initial) / self.beta_frames,
        )

    def sample(self, batch_size, idx):
        idxs = self._sample_proportional_idxs(batch_size, idx)
        beta = self._calculate_beta(self.beta_counter)

        p_min = self.min_tree[idx].min() / self.sum_tree[idx].sum()
        max_weight = (p_min * len(self.buffer)) ** (-beta)

        # Importance sampling weights:
        weights_, eps_d = [], []
        for i in idxs:
            eps_d.append(self.epsilon_d if i < self.buffer.n_demos else 0.0)
            p_sample = self.sum_tree[idx][i] / self.sum_tree[idx].sum()
            weight = (p_sample * len(self.buffer)) ** (-beta)
            weights_.append(weight / max_weight)

        weights = np.array(weights_, dtype=np.float64)
        eps_d = np.array(eps_d)
        transitions = self.buffer.sample_from_idxs(idxs)

        return transitions, weights, idxs, eps_d

    def update_priorities(self, idxs, priorities, idx):
        """Update priorities of sampled transitions."""
        assert len(idxs) == len(priorities)

        for ii, priority in zip(idxs, priorities):
            assert priority > 0
            assert 0 <= ii < len(self.buffer)

            self.sum_tree[idx][ii] = priority**self.alpha
            self.min_tree[idx][ii] = priority**self.alpha

            self._max_priority[idx] = max(self._max_priority[idx], priority)

    def __len__(self):
        return len(self.buffer)
