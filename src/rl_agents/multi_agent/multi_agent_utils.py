from dataclasses import dataclass

import gymnasium
import numpy as np
import torch

from rl_agents.common.env_spec import EnvSpec
from rl_agents.common.utils import format_obs, get_action_dim, get_obs_shape

# ########################### FILE HEADER ########################## #
# What the multi-agent wrappers, buffers and learners share:
# 1. MultiAgentSpec: the agents (names in a fixed order), their spaces, how
#    they are grouped (one learner and one buffer per group, the group's
#    agents as its env dimension) and what the critics see.
# 2. Functions between the per-agent dicts of the envs (PettingZoo parallel
#    API) and the per-group arrays of the learners: group_observations,
#    group_values, ungroup, ungroup_env_actions, global_state and
#    critic_observations.
# 3. For the Q critics of MADDPG and MATD3, the joint actions of all agents:
#    joint_actions, group_joint_actions and next_joint_actions.
# Users who coordinate the learners themselves use these functions too.
# ################################################################## #


@dataclass
class MultiAgentSpec:
    """
    The agents and how they are grouped, shared by the wrapper, the buffer and
    the learners, so they agree on the names, order, groups and spaces:
    - agents: the agent names in a fixed order (e.g. env.possible_agents);
    - observation_spaces, action_spaces: {name: space};
    - groups: {group: [names]}, one learner and one buffer per group. A
      group's agents share their networks (parameter sharing) and must have
      the same spaces;
    - state_space: the env's global state space (env.state()), or None to use
      the agents' observations concatenated in agent order;
    - centralized_critic: the critics see the global state (MAPPO), or each
      agent's own observation (IPPO);
    - global_obs_id: the global state seen by the critics gets a one-hot of
      the agent's index in agents appended.
    Built with build or from_env.
    """

    agents: list
    observation_spaces: dict
    action_spaces: dict
    groups: dict
    state_space: object = None
    centralized_critic: bool = True
    global_obs_id: bool = False

    @classmethod
    def build(
        cls,
        observation_spaces,
        action_spaces,
        agents=None,
        parameter_sharing=False,
        state_space=None,
        centralized_critic=True,
        global_obs_id=False,
    ):
        """
        observation_spaces and action_spaces are {name: space}; agents is the
        order (by default the order of observation_spaces). parameter_sharing:
        False (one group per agent, named after it), True (the agents with the
        same spaces share a group, named group_0, group_1, ...) or
        {group: [names]}.
        """
        agents = list(observation_spaces) if agents is None else list(agents)
        groups = make_groups(
            agents, observation_spaces, action_spaces, parameter_sharing
        )
        spec = cls(
            agents=agents,
            observation_spaces=dict(observation_spaces),
            action_spaces=dict(action_spaces),
            groups=groups,
            state_space=state_space,
            centralized_critic=centralized_critic,
            global_obs_id=global_obs_id,
        )
        if centralized_critic and state_space is None:
            # The concatenated observations must be flat (checked here):
            spec.global_state_space
        return spec

    @classmethod
    def from_env(cls, env, **kwargs):
        """
        From a PettingZoo-style parallel env (possible_agents,
        observation_space(agent), action_space(agent) and, if it has one,
        state_space). kwargs as in build.
        """
        agents = list(env.possible_agents)
        observation_spaces = {a: env.observation_space(a) for a in agents}
        action_spaces = {a: env.action_space(a) for a in agents}
        kwargs.setdefault("state_space", getattr(env, "state_space", None))
        return cls.build(observation_spaces, action_spaces, agents=agents, **kwargs)

    @property
    def state_storage_space(self):
        """
        The global state as stored (see global_state): state_space, or a flat
        Box for the agents' observations concatenated (they must be flat).
        """
        if self.state_space is not None:
            return self.state_space
        shapes = {a: get_obs_shape(self.observation_spaces[a]) for a in self.agents}
        not_flat = {a: s for a, s in shapes.items() if len(s) != 1}
        if not_flat:
            raise ValueError(
                f"The global state is the agents' observations concatenated, "
                f"which must be flat, not {not_flat}: give the env's state "
                "(state_space) or use centralized_critic=False."
            )
        size = sum(s[0] for s in shapes.values())
        return gymnasium.spaces.Box(-np.inf, np.inf, (size,), np.float32)

    @property
    def global_state_space(self):
        """
        The global state seen by the critics: state_storage_space, with the
        agent index one-hot appended if global_obs_id.
        """
        space = self.state_storage_space
        if not self.global_obs_id:
            return space
        shape = get_obs_shape(space)
        if len(shape) > 1:
            raise ValueError(
                "global_obs_id needs a flat state: the agent index is appended to it."
            )
        size = shape[0] + len(self.agents)
        return gymnasium.spaces.Box(-np.inf, np.inf, (size,), np.float32)

    @property
    def joint_action_space(self):
        """The agents' action spaces, in agent order (the joint action)."""
        return gymnasium.spaces.Tuple([self.action_spaces[a] for a in self.agents])

    @property
    def action_slices(self):
        """{name: (start, end)} of each agent's action in the flat joint action."""
        slices, start = {}, 0
        for agent in self.agents:
            end = start + get_action_dim(self.action_spaces[agent])
            slices[agent] = (start, end)
            start = end
        return slices

    def group_spec(self, group):
        """
        The group as a single-agent EnvSpec: its agents' observation and action
        spaces, with the agents as the envs (num_envs = number of agents).
        """
        members = self.groups[group]
        return EnvSpec(
            self.observation_spaces[members[0]],
            self.action_spaces[members[0]],
            num_envs=len(members),
        )

    def critic_action_space(self, group):
        """
        The action seen by the group's Q critic (MADDPG, MATD3): the joint
        action with a centralized critic, else the agent's own action.
        """
        if self.centralized_critic:
            return self.joint_action_space
        return self.action_spaces[self.groups[group][0]]

    def critic_observation_space(self, group):
        """What the group's critic sees: the global state, or its own observation."""
        if self.centralized_critic:
            return self.global_state_space
        return self.observation_spaces[self.groups[group][0]]


def make_groups(agents, observation_spaces, action_spaces, parameter_sharing):
    """{group: [names]} for parameter_sharing (see MultiAgentSpec.build)."""
    if parameter_sharing is False:
        return {agent: [agent] for agent in agents}
    if parameter_sharing is True:
        groups = []
        for agent in agents:
            for members in groups:
                same_obs = observation_spaces[members[0]] == observation_spaces[agent]
                same_act = action_spaces[members[0]] == action_spaces[agent]
                if same_obs and same_act:
                    members.append(agent)
                    break
            else:
                groups.append([agent])
        return {f"group_{i}": members for i, members in enumerate(groups)}
    groups = {group: list(members) for group, members in parameter_sharing.items()}
    grouped = [a for members in groups.values() for a in members]
    if sorted(grouped) != sorted(agents):
        raise ValueError(
            f"The groups must contain every agent exactly once: {groups} for "
            f"the agents {agents}."
        )
    for group, members in groups.items():
        for agent in members[1:]:
            same_obs = observation_spaces[members[0]] == observation_spaces[agent]
            same_act = action_spaces[members[0]] == action_spaces[agent]
            if not (same_obs and same_act):
                raise ValueError(
                    f"The agents of group {group} share their networks, so they "
                    f"need the same spaces: {members[0]} and {agent} differ."
                )
    return groups


def _get(values, agent, what):
    """values[agent], with a clear error if the agent is missing."""
    try:
        return values[agent]
    except KeyError:
        raise KeyError(
            f"No {what} for agent {agent}: every agent is needed at every step "
            "(for envs that remove agents, use supersuit.black_death_v3, which "
            "keeps them with zero observations)."
        ) from None


def group_observations(spec, observations):
    """{name: obs} -> {group: [n_agents, *obs_shape]} (see format_obs)."""
    return {
        group: np.concatenate(
            [
                format_obs(
                    _get(observations, a, "observation"), spec.observation_spaces[a]
                )
                for a in members
            ]
        )
        for group, members in spec.groups.items()
    }


def group_values(spec, values, what="value", dtype=np.float32):
    """{name: value} -> {group: [n_agents, ...]} (rewards, dones, actions, ...)."""
    return {
        group: np.stack(
            [np.asarray(_get(values, a, what), dtype=dtype) for a in members]
        )
        for group, members in spec.groups.items()
    }


def ungroup(spec, group_values):
    """{group: [n_agents, ...]} -> {name: value}."""
    return {
        agent: group_values[group][i]
        for group, members in spec.groups.items()
        for i, agent in enumerate(members)
    }


def ungroup_env_actions(spec, group_env_actions):
    """
    {group: env actions of the group's agents} -> {name: env action}, where a
    group's env actions are an array (one per agent) or, for Tuple spaces, a
    tuple of parts (one array per part, one entry per agent).
    """
    actions = {}
    for group, members in spec.groups.items():
        env_actions = group_env_actions[group]
        for i, agent in enumerate(members):
            if isinstance(env_actions, tuple):
                actions[agent] = tuple(part[i] for part in env_actions)
            else:
                actions[agent] = env_actions[i]
    return actions


def global_state(spec, observations, state=None):
    """
    The global state [state_dim] (flat) or [*state_shape]: state (from
    env.state()) if given, else the agents' observations concatenated in agent
    order. A given state is checked against spec.state_space (its shape; the
    layout is the env's responsibility).
    """
    if state is not None:
        if spec.state_space is None:
            raise ValueError(
                "A state was given but the spec has no state_space: build the spec "
                "with the env's state space (state_space=..., or from_env with an "
                "env that has state_space) so the critics and buffers are sized "
                "for it."
            )
        return format_obs(state, spec.state_space)[0]
    return np.concatenate(
        [
            format_obs(_get(observations, a, "observation"), spec.observation_spaces[a])
            .reshape(-1)
            .astype(np.float32)
            for a in spec.agents
        ]
    )


def critic_observations(spec, group, observations, state=None):
    """
    What the group's critic sees, one row per agent of the group: the global
    state (with the agent's one-hot index if global_obs_id), or, without a
    centralized critic, the agents' own observations.
    """
    members = spec.groups[group]
    if not spec.centralized_critic:
        return group_observations(spec, observations)[group]
    state = global_state(spec, observations, state)
    rows = np.repeat(state[None], len(members), axis=0)
    if spec.global_obs_id:
        ids = np.eye(len(spec.agents), dtype=np.float32)[
            [spec.agents.index(a) for a in members]
        ]
        rows = np.concatenate([rows.reshape(len(members), -1), ids], axis=-1)
    return rows


def joint_actions(spec, group_actions):
    """
    {group: [steps * n_agents, (seq_len,) action_dim]} (rows step by step,
    the group's agents in order, as the multi-agent replay buffers sample
    them) -> the joint actions [steps, (seq_len,) joint_action_dim], the
    agents' actions concatenated in agent order (see
    MultiAgentSpec.action_slices).
    """
    parts = []
    for agent in spec.agents:
        group = next(g for g, members in spec.groups.items() if agent in members)
        members = spec.groups[group]
        parts.append(group_actions[group][members.index(agent) :: len(members)])
    return torch.cat(parts, dim=-1)


def group_joint_actions(spec, joint, group):
    """
    The joint actions [steps, (seq_len,) joint_action_dim] repeated for each
    agent of the group, as its batch rows [steps * n_agents, (seq_len,)
    joint_action_dim].
    """
    return joint.repeat_interleave(len(spec.groups[group]), dim=0)


def next_joint_actions(spec, learners, batches):
    """
    The joint target actions [steps, (seq_len,) joint_action_dim] at the
    next observations of {group: batch}, from each group's learner (its
    target_actions(batch): the target actor, with target policy smoothing
    for MATD3, or a sample of the current policy for MASAC; the batch gives
    recurrent actors their stored hidden states), computed once for all
    learners.
    """
    with torch.no_grad():
        group_actions = {
            group: learner.target_actions(batches[group])
            for group, learner in learners.items()
        }
    return joint_actions(spec, group_actions)
