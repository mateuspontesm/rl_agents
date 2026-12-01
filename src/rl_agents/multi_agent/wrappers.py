import numpy as np

from rl_agents.multi_agent.maddpg import MADDPG
from rl_agents.multi_agent.mappo import MAPPO
from rl_agents.multi_agent.multi_agent_utils import (
    critic_observations,
    group_joint_actions,
    group_observations,
    group_values,
    joint_actions,
    next_joint_actions,
    ungroup,
    ungroup_env_actions,
)

# ########################### FILE HEADER ########################## #
# Wrappers: the agents of a MultiAgentSpec behind per-agent dicts (the
# PettingZoo parallel API), one learner per group. They are a convenience:
# users can coordinate the learners themselves with the functions of
# multi_agent_utils, as they write their own runners.
# 1. OnPolicyWrapper: on-policy learners (MAPPO, MAA2C).
# 2. OffPolicyWrapper: off-policy learners (MADDPG, MATD3).
# ################################################################## #


class OnPolicyWrapper:
    """
    One on-policy learner per group of spec (MAPPO by default, or MAA2C),
    behind per-agent dicts:

        agent = OnPolicyWrapper(spec)
        buffer = OnPolicyBufferMA(spec, recurrent=agent.recurrent)
        h_actor, h_critic = agent.reset()
        actions, next_h_actor = agent.act(observations, h_actor)
        values, next_h_critic = agent.estimate_value(
            observations, state=state, hidden=h_critic
        )
        env.step(agent.transform_action_for_env(actions))

    Each learner is built as learner(spec, group, **learner_kwargs) and reads
    its group's spaces from spec (see MultiAgentSpec: parameter sharing,
    centralized critic).
    learners ({group: learner}) gives some groups other learners, built by
    the user (another algorithm, a frozen policy, ...). Hidden states are
    opaque {group: hidden} dicts, as returned by reset, act and estimate_value.
    """

    def __init__(self, spec, learner=MAPPO, learners=None, **learner_kwargs):
        self.spec = spec
        unknown = set(learners or {}) - set(spec.groups)
        if unknown:
            raise ValueError(
                f"learners has groups that are not in spec.groups: {sorted(unknown)} "
                f"(the groups are {list(spec.groups)})."
            )
        self.learners = {}
        for group in spec.groups:
            if learners is not None and group in learners:
                self.learners[group] = learners[group]
                continue
            self.learners[group] = learner(spec, group, **learner_kwargs)

    @property
    def recurrent(self):
        """{group: whether its networks are recurrent} (for OnPolicyBufferMA)."""
        return {group: learner.rec for group, learner in self.learners.items()}

    def reset(self):
        """Initial hidden states ({group: h_actor}, {group: h_critic})."""
        hidden = {group: learner.reset() for group, learner in self.learners.items()}
        return (
            {group: h[0] for group, h in hidden.items()},
            {group: h[1] for group, h in hidden.items()},
        )

    def act(self, observations, hidden=None, action_masks=None, explore=True):
        """
        Actions {name: action} (in the agents' format, see action_to_env) for
        the observations {name: obs}, and the new actor hidden states.
        """
        group_obs = group_observations(self.spec, observations)
        group_masks = (
            None
            if action_masks is None
            else group_values(self.spec, action_masks, "action mask")
        )
        actions, new_hidden = {}, {}
        for group, learner in self.learners.items():
            actions[group], new_hidden[group] = learner.act(
                group_obs[group],
                hidden=None if hidden is None else hidden[group],
                action_mask=None if group_masks is None else group_masks[group],
                explore=explore,
            )
        return ungroup(self.spec, actions), new_hidden

    def estimate_value(self, observations, *, state=None, hidden=None):
        """
        Values {name: value} of the critics for the observations {name: obs}
        (and the env's state, for a centralized critic; None: the observations
        concatenated), and the new critic hidden states.
        """
        values, new_hidden = {}, {}
        for group, learner in self.learners.items():
            values[group], new_hidden[group] = learner.estimate_value(
                critic_observations(self.spec, group, observations, state),
                hidden=None if hidden is None else hidden[group],
            )
        return ungroup(self.spec, values), new_hidden

    def transform_action_for_env(self, actions):
        """Actions {name: action} in the format of the env, for env.step."""
        group_actions = group_values(self.spec, actions, "action")
        env_actions = {
            group: learner.transform_action_for_env(group_actions[group])
            for group, learner in self.learners.items()
        }
        return ungroup_env_actions(self.spec, env_actions)

    def update(self, batches):
        """Updates each learner on its group's batch ({group: MultiAgentBatch})."""
        return {
            group: learner.update(batches[group])
            for group, learner in self.learners.items()
        }

    def get_model(self):
        """{group: the learner's get_model()}, to save the actors."""
        return {group: learner.get_model() for group, learner in self.learners.items()}

    def load_actor_states(self, models):
        """Loads {group: model} (as from get_model) into the actors."""
        for group, learner in self.learners.items():
            learner.load_actor_state(models[group]["state_dict"])

    def update_lr(self, fraction):
        """Sets the learning rates of every learner to fraction of their initial value."""
        for learner in self.learners.values():
            learner.update_lr(fraction)


class OffPolicyWrapper:
    """
    One off-policy learner per group of spec (MADDPG by default, MATD3 or
    MASAC),
    behind per-agent dicts:

        agent = OffPolicyWrapper(spec)
        buffer = ReplayBufferMA(spec)
        actions, _ = agent.act(observations)
        env.step(agent.transform_action_for_env(actions))
        buffer.push(observations, actions, rewards, next_observations, ...)
        agent.update(buffer.sample(256))

    Each learner is built as learner(spec, group, **learner_kwargs) and reads
    its group's spaces from spec (see MultiAgentSpec: parameter sharing,
    centralized critic). With a centralized critic, update computes
    the joint actions and the joint target actions once (joint_actions,
    next_joint_actions) and passes them to every learner. learners
    ({group: learner}) gives some groups other learners, built by the user
    (they need target_actions(batch) for the joint target actions). Hidden
    states are opaque {group: hidden} dicts (None for the feedforward
    learners). With recurrent networks (any of recurrent's values), use
    RecReplayBufferMA, pass the hidden states to act and push the ones used
    to act on each step:

        h_actor, _ = agent.reset()
        actions, next_h_actor = agent.act(observations, hidden=h_actor)
        buffer.push(..., hidden_actor=h_actor)
    """

    def __init__(self, spec, learner=MADDPG, learners=None, **learner_kwargs):
        self.spec = spec
        unknown = set(learners or {}) - set(spec.groups)
        if unknown:
            raise ValueError(
                f"learners has groups that are not in spec.groups: {sorted(unknown)} "
                f"(the groups are {list(spec.groups)})."
            )
        self.learners = {}
        for group in spec.groups:
            if learners is not None and group in learners:
                self.learners[group] = learners[group]
                continue
            self.learners[group] = learner(spec, group, **learner_kwargs)

    @property
    def recurrent(self):
        """{group: whether its networks are recurrent} (RecReplayBufferMA if any)."""
        return {group: learner.rec for group, learner in self.learners.items()}

    def reset(self):
        """Initial hidden states ({group: h_actor}, {group: h_critic})."""
        hidden = {group: learner.reset() for group, learner in self.learners.items()}
        return (
            {group: h[0] for group, h in hidden.items()},
            {group: h[1] for group, h in hidden.items()},
        )

    def reset_noise(self):
        """
        Restarts the learners' exploration noises at the start of episodes
        (MADDPG and MATD3; MASAC explores by sampling and has none).
        """
        for learner in self.learners.values():
            if hasattr(learner, "reset_noise"):
                learner.reset_noise()

    def act(self, observations, hidden=None, action_masks=None, explore=True, t=0):
        """
        Actions {name: action} (in the agents' format, see action_to_env) for
        the observations {name: obs}, with exploration noise when explore (t
        is the step, for noises that decay), and the new actor hidden states.
        """
        group_obs = group_observations(self.spec, observations)
        group_masks = (
            None
            if action_masks is None
            else group_values(self.spec, action_masks, "action mask")
        )
        actions, new_hidden = {}, {}
        for group, learner in self.learners.items():
            actions[group], new_hidden[group] = learner.act(
                group_obs[group],
                hidden=None if hidden is None else hidden[group],
                action_mask=None if group_masks is None else group_masks[group],
                explore=explore,
                t=t,
            )
        return ungroup(self.spec, actions), new_hidden

    def act_tensor(
        self, observations, hidden=None, action_masks=None, explore=True, t=0
    ):
        """
        {group: actions [N * n_agents, action_dim]} (tensors) for
        {group: observations [N * n_agents, *obs_shape]} tensors on the
        device: N steps (e.g. model branches) of each group, step by step, the
        group's agents in order (the layout of ReplayBufferMA's batches),
        without formatting. With each learner's exploration (noise per agent
        row, or sampling) when explore; hidden and action_masks are
        {group: value} dicts or None. Also returns the new actor hidden states.
        """
        actions, new_hidden = {}, {}
        for group, learner in self.learners.items():
            actions[group], new_hidden[group] = learner.act_tensor(
                observations[group],
                hidden=None if hidden is None else hidden[group],
                action_mask=None if action_masks is None else action_masks[group],
                explore=explore,
                t=t,
            )
        return actions, new_hidden

    def estimate_value(self, observations, actions, *, state=None, hidden=None):
        """
        Q-values {name: value} of the critics for the observations and
        actions {name: ...} (and the env's state, for a centralized critic;
        None: the observations concatenated), and the new critic hidden
        states. A centralized critic sees the joint action: the agents'
        actions concatenated in agent order.
        """
        spec = self.spec
        group_actions = group_values(spec, actions, "action")
        if spec.centralized_critic:
            joint = np.concatenate(
                [
                    np.asarray(actions[a], dtype=np.float32).reshape(-1)
                    for a in spec.agents
                ]
            )
        values, new_hidden = {}, {}
        for group, learner in self.learners.items():
            n_agents = len(spec.groups[group])
            critic_actions = (
                np.repeat(joint[None], n_agents, axis=0)
                if spec.centralized_critic
                else group_actions[group]
            )
            values[group], new_hidden[group] = learner.estimate_value(
                critic_observations(spec, group, observations, state),
                critic_actions,
                hidden=None if hidden is None else hidden[group],
            )
        return ungroup(spec, values), new_hidden

    def transform_action_for_env(self, actions):
        """Actions {name: action} in the format of the env, for env.step."""
        group_actions = group_values(self.spec, actions, "action")
        env_actions = {
            group: learner.transform_action_for_env(group_actions[group])
            for group, learner in self.learners.items()
        }
        return ungroup_env_actions(self.spec, env_actions)

    def update(self, batches):
        """
        Updates each learner on its group's batch ({group: MultiAgentBatch},
        from ReplayBufferMA.sample or RecReplayBufferMA.sample), with the
        joint actions and the joint target actions for a centralized critic.
        """
        spec = self.spec
        if not spec.centralized_critic:
            return {
                group: learner.update(batches[group])
                for group, learner in self.learners.items()
            }
        joint = joint_actions(spec, {g: b.actions for g, b in batches.items()})
        next_joint = next_joint_actions(spec, self.learners, batches)
        return {
            group: learner.update(
                batches[group],
                joint_actions=group_joint_actions(spec, joint, group),
                next_joint_actions=group_joint_actions(spec, next_joint, group),
            )
            for group, learner in self.learners.items()
        }

    def get_model(self):
        """{group: the learner's get_model()}, to save the actors."""
        return {group: learner.get_model() for group, learner in self.learners.items()}

    def load_actor_states(self, models):
        """Loads {group: model} (as from get_model) into the actors."""
        for group, learner in self.learners.items():
            learner.load_actor_state(models[group]["state_dict"])

    def update_lr(self, fraction):
        """Sets the learning rates of every learner to fraction of their initial value."""
        for learner in self.learners.values():
            learner.update_lr(fraction)
