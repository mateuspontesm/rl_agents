from dataclasses import dataclass, fields
from typing import Optional

import gymnasium
import numpy as np
import torch

from rl_agents.buffers.buffer import OnPolicyBuffer
from rl_agents.buffers.rec_buffer import RecOnPolicyBuffer
from rl_agents.buffers.rec_replay_buffer import RecReplayBuffer
from rl_agents.buffers.replay_buffer import ReplayBuffer
from rl_agents.common.env_spec import EnvSpec
from rl_agents.common.transitions import Batch
from rl_agents.multi_agent.multi_agent_utils import (
    critic_observations,
    global_state,
    group_observations,
    group_values,
)

# ########################### FILE HEADER ########################## #
# Multi-agent buffers, built from the single-agent ones (one per group of
# agents, the group's agents as its envs):
# 1. MultiAgentBatch: a group's Batch with the centralized critic's inputs.
# 2. OnPolicyBufferMA: per-group on-policy buffers (MAPPO, MAA2C, IPPO).
# 3. ReplayBufferMA: per-group replay buffers sampled at the same steps
#    (MADDPG, MATD3, MASAC), with the global state stored once per step.
# 4. RecReplayBufferMA: the same with per-group RecReplayBuffers, for
#    recurrent learners: the same windows (steps, padding, traj_masks) in
#    every group, with each agent's stored hidden states.
# ################################################################## #


@dataclass
class MultiAgentBatch(Batch):
    """
    A group's Batch, with what its centralized critic sees (None without a
    centralized critic: the critic then sees observations).
    """

    critic_observations: Optional[torch.Tensor] = None
    next_critic_observations: Optional[torch.Tensor] = None


def critic_rows(spec, states, group, sequence=False):
    """
    The global states [steps, *state_shape] (tensor; [steps, T, *state_shape]
    with sequence) repeated for each agent of the group (rows step by step,
    the agents in order), with the agent's one-hot index appended if
    spec.global_obs_id (at every time step of a sequence): what the group's
    centralized critic sees, as ReplayBufferMA, RecReplayBufferMA and
    ModelReplayBufferMA sample it.
    """
    members = spec.groups[group]
    rows = states.repeat_interleave(len(members), dim=0)
    if not spec.global_obs_id:
        return rows
    ids = np.eye(len(spec.agents), dtype=np.float32)[
        [spec.agents.index(a) for a in members]
    ]
    ids = np.tile(ids, (states.shape[0], 1))
    lead = rows.shape[:2] if sequence else rows.shape[:1]
    if sequence:
        ids = np.repeat(ids[:, None], rows.shape[1], axis=1)
    ids = torch.as_tensor(ids, device=rows.device)
    return torch.cat([rows.reshape(*lead, -1), ids], dim=-1)


class OnPolicyBufferMA:
    """
    On-policy buffer for the agents of a MultiAgentSpec: for each group, an
    OnPolicyBuffer, or a RecOnPolicyBuffer when the group's networks are
    recurrent (recurrent: a bool, or {group: bool} such as the wrapper's
    recurrent), with the group's agents as its envs. Returns and advantages
    are per agent, from its own rewards and values.

    With a centralized critic, each group also has a twin buffer of the same
    type for what its critic sees (the global state, see critic_observations),
    pushed the same dones: both cut and pad their sequences alike, so their
    rows match.

    Every agent must be in the dicts at every step (for envs that remove
    agents, use supersuit.black_death_v3).
    """

    def __init__(
        self,
        spec,
        recurrent=False,
        sequence_length=-1,
        capacity=int(1e4),
        gamma=0.9,
        gae=False,
        gae_lmb=0.5,
        standardize_rewards=False,
    ):
        self.spec = spec
        returns_kwargs = {
            "gamma": gamma,
            "gae": gae,
            "gae_lmb": gae_lmb,
            "standardize_rewards": standardize_rewards,
        }
        self.buffers, self.critic_buffers = {}, {}
        for group, members in spec.groups.items():
            rec = recurrent[group] if isinstance(recurrent, dict) else recurrent
            if rec:
                kwargs = {"capacity": capacity, "sequence_length": sequence_length}
                buffer_class = RecOnPolicyBuffer
            else:
                kwargs, buffer_class = {}, OnPolicyBuffer
            group_spec = spec.group_spec(group)
            self.buffers[group] = buffer_class(group_spec, **kwargs, **returns_kwargs)
            if spec.centralized_critic:
                critic_spec = EnvSpec(
                    spec.critic_observation_space(group),
                    group_spec.action_space,
                    num_envs=len(members),
                )
                self.critic_buffers[group] = buffer_class(
                    critic_spec, **kwargs, **returns_kwargs
                )

    def reset(self):
        """Empties the buffers (call after each update)."""
        for buffer in [*self.buffers.values(), *self.critic_buffers.values()]:
            buffer.reset()

    def push(
        self,
        observations,
        actions,
        rewards,
        next_observations,
        terminations,
        truncations,
        values,
        next_values,
        state=None,
        next_state=None,
        hidden_actor=None,
        hidden_critic=None,
        action_masks=None,
    ):
        """
        Adds a step. Everything is a {name: value} dict, except state and
        next_state (env.state() before and after the step, or None for the
        concatenated observations) and the hidden states ({group: hidden}, as
        returned by the wrapper's reset, act and estimate_value).
        """
        spec = self.spec
        group_obs = group_observations(spec, observations)
        group_next_obs = group_observations(spec, next_observations)
        group_actions = group_values(spec, actions, "action")
        group_rewards = group_values(spec, rewards, "reward")
        group_terminals = group_values(spec, terminations, "termination")
        group_truncations = group_values(spec, truncations, "truncation")
        group_vals = group_values(spec, values, "value")
        group_next_vals = group_values(spec, next_values, "next value")
        group_masks = (
            None
            if action_masks is None
            else group_values(spec, action_masks, "action mask")
        )
        for group in spec.groups:
            # done = terminal or truncated ends the episode; terminal means no
            # bootstrap:
            done = np.logical_or(group_terminals[group], group_truncations[group])
            step = {
                "action": group_actions[group],
                "reward": group_rewards[group],
                "done": done.astype(np.float32),
                "value": group_vals[group].reshape(-1),
                "next_value": group_next_vals[group].reshape(-1),
                "terminal": group_terminals[group],
            }
            self.buffers[group].push(
                observation=group_obs[group],
                next_observation=group_next_obs[group],
                hidden_actor=None if hidden_actor is None else hidden_actor[group],
                hidden_critic=None if hidden_critic is None else hidden_critic[group],
                action_mask=None if group_masks is None else group_masks[group],
                **step,
            )
            if spec.centralized_critic:
                self.critic_buffers[group].push(
                    observation=critic_observations(spec, group, observations, state),
                    next_observation=critic_observations(
                        spec, group, next_observations, next_state
                    ),
                    **step,
                )

    def sample(self):
        """{group: MultiAgentBatch} of all stored steps (see the buffers' sample)."""
        batches = {}
        for group, buffer in self.buffers.items():
            batch = buffer.sample()
            data = {f.name: getattr(batch, f.name) for f in fields(batch)}
            if self.spec.centralized_critic:
                critic_batch = self.critic_buffers[group].sample()
                data["critic_observations"] = critic_batch.observations
                data["next_critic_observations"] = critic_batch.next_observations
            batches[group] = MultiAgentBatch(**data)
        return batches

    def __len__(self):
        return len(next(iter(self.buffers.values())))


class ReplayBufferMA:
    """
    Replay buffer for the agents of a MultiAgentSpec: for each group, a
    ReplayBuffer with the group's agents as its envs, sampled at the same
    steps for every group, so the joint actions of a step can be rebuilt
    (see joint_actions). Rows of a group's batch go step by step, the group's
    agents in order.

    Capacity counts steps: a group's buffer holds capacity * n_agents rows,
    one per agent per step, so step s of every group is at the same place.
    With a centralized critic, the global state (env.state(), or the
    observations concatenated) is stored once per step in its own buffer and
    repeated for each agent's row when sampling.

    n_step > 1 assumes the agents' episodes end together (the n-step window
    of the state ends at the first done of any agent). Every agent must be in
    the dicts at every step (for envs that remove agents, use
    supersuit.black_death_v3). Feedforward networks (RecReplayBufferMA for
    recurrent ones).
    """

    def __init__(self, spec, capacity=int(1e5), n_step=1, gamma=0.99):
        self.spec = spec
        self.capacity = capacity
        self.buffers = {}
        for group, members in spec.groups.items():
            self.buffers[group] = ReplayBuffer(
                spec.group_spec(group),
                capacity=capacity * len(members),
                n_step=n_step,
                gamma=gamma,
            )
        self.state_buffer = None
        if spec.centralized_critic:
            # One row per step; the action is a placeholder:
            state_spec = EnvSpec(
                spec.state_storage_space,
                gymnasium.spaces.Box(0, 1, (1,), np.float32),
            )
            self.state_buffer = ReplayBuffer(
                state_spec,
                capacity=capacity,
                n_step=n_step,
                gamma=gamma,
            )

    def push(
        self,
        observations,
        actions,
        rewards,
        next_observations,
        terminations,
        truncations,
        state=None,
        next_state=None,
        action_masks=None,
        t=None,
    ):
        """
        Adds a step. Everything is a {name: value} dict, except state and
        next_state (env.state() before and after the step, or None for the
        observations concatenated) and t, optional, the step's index in its
        episode, common to the agents (sampled as batch.t, the same for every
        agent's row; given from the first push on, or never).
        """
        spec = self.spec
        group_obs = group_observations(spec, observations)
        group_next_obs = group_observations(spec, next_observations)
        group_actions = group_values(spec, actions, "action")
        group_rewards = group_values(spec, rewards, "reward")
        group_terminals = group_values(spec, terminations, "termination")
        group_truncations = group_values(spec, truncations, "truncation")
        group_masks = (
            None
            if action_masks is None
            else group_values(spec, action_masks, "action mask")
        )
        any_done = False
        for group, buffer in self.buffers.items():
            done = np.logical_or(group_terminals[group], group_truncations[group])
            any_done = any_done or bool(done.any())
            buffer.push(
                observation=group_obs[group],
                action=group_actions[group],
                reward=group_rewards[group],
                next_observation=group_next_obs[group],
                done=done.astype(np.float32),
                terminal=group_terminals[group],
                action_mask=None if group_masks is None else group_masks[group],
                # One entry per agent of the group:
                t=None if t is None else np.full(len(spec.groups[group]), t),
            )
        if self.state_buffer is not None:
            self.state_buffer.push(
                observation=global_state(spec, observations, state),
                action=np.zeros(1, np.float32),
                reward=0.0,
                next_observation=global_state(spec, next_observations, next_state),
                done=any_done,
            )

    def sample(self, batch_size):
        """
        {group: MultiAgentBatch} of batch_size steps sampled uniformly (no
        repeats), the same steps for every group: [batch_size * n_agents, dim]
        tensors, step by step.
        """
        steps = np.random.choice(len(self), size=batch_size, replace=False)
        return self.sample_from_steps(steps)

    def sample_from_steps(self, steps):
        """
        {group: MultiAgentBatch} of the given steps (indices in [0, len)), in
        their order: [len(steps) * n_agents, dim] tensors, step by step, the
        group's agents in order.
        """
        steps = np.asarray(steps)
        states = None
        if self.state_buffer is not None:
            states = self.state_buffer.sample_from_idxs(steps)
        batches = {}
        for group, buffer in self.buffers.items():
            n_agents = len(self.spec.groups[group])
            rows = (steps[:, None] * n_agents + np.arange(n_agents)).reshape(-1)
            batch = buffer.sample_from_idxs(rows)
            data = {f.name: getattr(batch, f.name) for f in fields(batch)}
            if states is not None:
                data["critic_observations"] = critic_rows(
                    self.spec, states.observations, group
                )
                data["next_critic_observations"] = critic_rows(
                    self.spec, states.next_observations, group
                )
            batches[group] = MultiAgentBatch(**data)
        return batches

    def __len__(self):
        """Number of steps stored."""
        group, buffer = next(iter(self.buffers.items()))
        return len(buffer) // len(self.spec.groups[group])


class RecReplayBufferMA:
    """
    Replay buffer of sequences for recurrent learners of a MultiAgentSpec
    (stored-state windows, see RecReplayBuffer): for each group, a
    RecReplayBuffer with the group's agents as its envs, holding each agent's
    hidden states (actor and critic) per row; with a centralized critic, the
    global state in its own RecReplayBuffer (one row per step), as
    ReplayBufferMA.

    The window start steps are sampled once and used in every group and for
    the state, so a sample is the same windows everywhere: the same steps,
    padding and traj_masks, in every agent's rows. That holds because every
    buffer gets the same episode ends: a step ends the episode of every
    agent when any agent's episode ends (done = any agent terminated or
    truncated; each agent keeps its own terminal, so only a terminated
    agent's value is not bootstrapped). Capacity counts steps. Every agent
    must be in the dicts at every step (for envs that remove agents, use
    supersuit.black_death_v3).
    """

    def __init__(
        self, spec, capacity=int(1e5), sequence_length=3, n_step=1, gamma=0.99
    ):
        self.spec = spec
        self.capacity = capacity
        self.sequence_length = sequence_length
        kwargs = {"sequence_length": sequence_length, "n_step": n_step, "gamma": gamma}
        self.buffers = {
            group: RecReplayBuffer(
                spec.group_spec(group), capacity=capacity * len(members), **kwargs
            )
            for group, members in spec.groups.items()
        }
        self.state_buffer = None
        if spec.centralized_critic:
            # One row per step; the action is a placeholder:
            state_spec = EnvSpec(
                spec.state_storage_space,
                gymnasium.spaces.Box(0, 1, (1,), np.float32),
            )
            self.state_buffer = RecReplayBuffer(state_spec, capacity=capacity, **kwargs)

    def push(
        self,
        observations,
        actions,
        rewards,
        next_observations,
        terminations,
        truncations,
        state=None,
        next_state=None,
        hidden_actor=None,
        hidden_critic=None,
        action_masks=None,
    ):
        """
        Adds a step. Everything is a {name: value} dict, except state and
        next_state (env.state() before and after the step, or None for the
        observations concatenated) and the hidden states used to act on the
        step ({group: hidden}, as the wrapper's reset and act return them;
        None for groups whose networks are feedforward, or for all).
        """
        spec = self.spec
        group_obs = group_observations(spec, observations)
        group_next_obs = group_observations(spec, next_observations)
        group_actions = group_values(spec, actions, "action")
        group_rewards = group_values(spec, rewards, "reward")
        group_terminals = group_values(spec, terminations, "termination")
        group_truncations = group_values(spec, truncations, "truncation")
        group_masks = (
            None
            if action_masks is None
            else group_values(spec, action_masks, "action mask")
        )
        # The episode ends for every agent when it ends for any agent:
        any_done = any(
            bool(np.any(group_terminals[g]) or np.any(group_truncations[g]))
            for g in spec.groups
        )
        for group, buffer in self.buffers.items():
            n_agents = len(spec.groups[group])
            buffer.push(
                observation=group_obs[group],
                action=group_actions[group],
                reward=group_rewards[group],
                next_observation=group_next_obs[group],
                done=np.full(n_agents, any_done, np.float32),
                terminal=np.asarray(group_terminals[group], np.float32),
                action_mask=None if group_masks is None else group_masks[group],
                hidden_actor=None if hidden_actor is None else hidden_actor.get(group),
                hidden_critic=(
                    None if hidden_critic is None else hidden_critic.get(group)
                ),
            )
        if self.state_buffer is not None:
            self.state_buffer.push(
                observation=global_state(spec, observations, state),
                action=np.zeros(1, np.float32),
                reward=0.0,
                next_observation=global_state(spec, next_observations, next_state),
                done=any_done,
            )

    def sample(self, batch_size):
        """
        {group: MultiAgentBatch} of batch_size windows, the same for every
        group (see sample_from_steps): window starts sampled uniformly among
        the stored steps (no repeats), or, with sequence_length=-1, whole
        episodes from their first stored step (with repeats if fewer are
        stored).
        """
        if self.sequence_length > 0:
            steps = np.random.choice(len(self), size=batch_size, replace=False)
        else:
            firsts = np.flatnonzero(self._step_ep_steps() == 0)
            steps = np.random.choice(
                firsts, size=batch_size, replace=len(firsts) < batch_size
            )
        return self.sample_from_steps(steps)

    def _step_ep_steps(self):
        """The episode step of each stored step (the first group's first agent)."""
        group, buffer = next(iter(self.buffers.items()))
        n_agents = len(self.spec.groups[group])
        return buffer.ep_steps[: len(buffer)][::n_agents]

    def sample_from_steps(self, steps):
        """
        {group: MultiAgentBatch} of the windows around the given steps
        (indices in [0, len)), in their order: [len(steps) * n_agents, T, dim]
        tensors, rows step by step and the group's agents in order, with
        traj_masks, the initial hidden states of each agent's row (h_actor,
        h_critic: [n_layers, len(steps) * n_agents, hidden], or [hx, cx]) and
        the critic observations [len(steps) * n_agents, T, ...] at the same
        steps.
        """
        steps = np.asarray(steps)
        states = None
        if self.state_buffer is not None:
            states = self.state_buffer.sample_from_idxs(steps)
        batches = {}
        for group, buffer in self.buffers.items():
            n_agents = len(self.spec.groups[group])
            rows = (steps[:, None] * n_agents + np.arange(n_agents)).reshape(-1)
            batch = buffer.sample_from_idxs(rows)
            data = {f.name: getattr(batch, f.name) for f in fields(batch)}
            if states is not None:
                data["critic_observations"] = critic_rows(
                    self.spec, states.observations, group, sequence=True
                )
                data["next_critic_observations"] = critic_rows(
                    self.spec, states.next_observations, group, sequence=True
                )
            batches[group] = MultiAgentBatch(**data)
        return batches

    def __len__(self):
        """Number of steps stored."""
        group, buffer = next(iter(self.buffers.items()))
        return len(buffer) // len(self.spec.groups[group])
