import numpy as np
import torch

from rl_agents.buffers.model_buffer import ModelReplayBufferMA, model_state_layout
from rl_agents.common.noises import OUNoise
from rl_agents.common.transitions import concat_batches
from rl_agents.common.utils import get_space_type
from rl_agents.model_based.mbpo import (
    ACTION_SPACES,
    DEVICE,
    WEIGHT_DECAYS,
    executed_action,
    fit_dynamics,
)
from rl_agents.models.dynamics import DynamicsEnsemble
from rl_agents.multi_agent.multi_agent_utils import joint_actions


class MAMBPO:
    """
    Multi-agent MBPO (MAMBPO, https://arxiv.org/abs/2103.03662, built on
    MBPO, https://arxiv.org/abs/1906.08253) around the off-policy learners of
    an OffPolicyWrapper (MADDPG, MATD3, MASAC, or one per group): a single
    centralized dynamics ensemble over the model state and the joint action
    is fit on the real steps of a ReplayBufferMA; short rollouts of all the
    agents' policies in the model, branched from real steps, fill a model
    buffer (ModelReplayBufferMA); the learners are updated on batches of
    real_ratio real steps and model ones. The wrapper is used through
    act_tensor (the rollouts, explore=True) and update(batches).

    The model state is every agent's observation concatenated in agent order,
    then the env state (env.state()) when spec.state_space is set with a
    centralized critic (see model_state_layout). The model predicts the
    change of the model state and one reward per agent from the model state
    and the joint executed action (executed_action per agent: hard one-hots
    for relaxed actions, clipped Box values); the model buffer stores the
    agents' own actions, as the real buffer does.

    The training loop stays the user's:

        agent = OffPolicyWrapper(spec, learner=MASAC)
        buffer = ReplayBufferMA(spec, gamma=0.99)  # n_step=1, push t
        mambpo = MAMBPO(spec, agent, termination_fn=..., gamma=0.99)
        ...
        buffer.push(observations, actions, rewards, next_observations,
                    terminations, truncations, t=t)
        if step % 250 == 0:
            mambpo.train_model(buffer)
            mambpo.rollout(buffer)
        for _ in range(20):
            mambpo.update(buffer, batch_size=256)

    Episode ends in the model:
    - termination_fn(states, actions, next_states, t) -> terminated, [N] (all
      the agents) or [N, n_agents] (numpy arrays: model states [N,
      state_dim], the joint executed action [N, joint_action_dim] in agent
      order, t [N, 1] or None). Without termination_fn, a learned done head
      (one binary output per agent of the ensemble) decides (probability >
      0.5);
    - max_episode_steps truncates the branches (they end but still
      bootstrap), as the env's time limit. It needs t in the replay buffer.
    A branch ends at the first termination of any agent (as ReplayBufferMA's
    n-step returns assume common episode ends); the other agents' last steps
    are stored as done, not terminal.

    Flat Box observations (and env state) only; feedforward learners
    (as the multi-agent off-policy learners are) without action masks,
    OUNoise or their own transform_action_for_env (all checked).
    """

    def __init__(
        self,
        spec,
        agent,
        termination_fn=None,
        max_episode_steps=None,
        rollout_length=1,
        rollout_batch_size=100_000,
        real_ratio=0.05,
        model_buffer_capacity=None,
        gamma=0.99,
        model_lr=1e-3,
        weight_decays=WEIGHT_DECAYS,
        model_kwargs=None,
        fit_kwargs=None,
    ):
        """
        Parameters
        ----------
        spec
            MultiAgentSpec of the env (flat Box observations)
        agent
            An OffPolicyWrapper (act_tensor and update(batches)) of
            feedforward learners without masking, OUNoise or their own
            transform_action_for_env
        termination_fn, optional
            termination_fn(states, actions, next_states, t) -> terminated,
            see the class docstring, by default None (a learned done head)
        max_episode_steps, optional
            Steps after which a branch is truncated (the env's time limit),
            by default None (none)
        rollout_length, optional
            Steps of each rollout (k), by default 1 (an attribute, which can
            be scheduled during training)
        rollout_batch_size, optional
            Branches started at each rollout, by default 100_000 (MBPO)
        real_ratio, optional
            Fraction of real steps in the learners' batches, by default 0.05
        model_buffer_capacity, optional
            Steps of the model buffer, by default None: 4 rollouts
            (4 * rollout_batch_size * rollout_length)
        gamma, optional
            Discount of the model transitions: the replay buffer's gamma
            (checked by train_model), by default 0.99
        model_lr, optional
            Adam learning rate of the dynamics ensemble, by default 1e-3
        weight_decays, optional
            L2 weight of each ensemble layer, by default MBPO's (see MBPO)
        model_kwargs, optional
            Keyword arguments of DynamicsEnsemble (its architecture: n_models,
            n_elites, width, n_layers), by default None (MBPO's)
        fit_kwargs, optional
            Keyword arguments of fit_dynamics, by default None
        """
        for name in spec.agents:
            obs_space = spec.observation_spaces[name]
            if get_space_type(obs_space) != "Box" or len(obs_space.shape) != 1:
                raise ValueError(
                    f"MAMBPO needs flat Box observations: {name} has {obs_space}."
                )
            space_type = get_space_type(spec.action_spaces[name])
            if space_type not in ACTION_SPACES:
                raise NotImplementedError(
                    f"{space_type} action spaces are not supported by MAMBPO ({name})."
                )
        for group, learner in agent.learners.items():
            if getattr(learner, "rec", False):
                raise ValueError(
                    f"MAMBPO takes feedforward learners only (group {group} has "
                    "recurrent networks): the model branches start from single "
                    "steps, without hidden states."
                )
            if getattr(learner, "masking", False):
                raise ValueError(
                    f"MAMBPO does not support action masks (group {group}): the "
                    "model does not predict them."
                )
            if any(isinstance(n, OUNoise) for n in (getattr(learner, "noise", None) or [])):
                raise ValueError(
                    f"MAMBPO does not support OUNoise (group {group}): its process "
                    "follows an episode's steps, which the model branches do not. "
                    "Use NormalNoise (the default)."
                )
            if hasattr(getattr(learner, "actor", None), "transform_action_for_env"):
                raise ValueError(
                    f"MAMBPO does not support actors with their own "
                    f"transform_action_for_env (group {group}): the model is fit "
                    "on the default conversion (executed_action)."
                )
        self.spec = spec
        self.agent = agent
        self.termination_fn = termination_fn
        self.max_episode_steps = max_episode_steps
        self.rollout_length = rollout_length
        self.rollout_batch_size = rollout_batch_size
        self.real_ratio = real_ratio
        self.gamma = gamma
        self.fit_kwargs = dict(fit_kwargs or {})

        # The env state is in the model state when ReplayBufferMA stores it
        # (a centralized critic) and it is not the observations concatenated:
        self.with_state = spec.state_space is not None and spec.centralized_critic
        self.obs_slices, self.state_slice, self.state_dim = model_state_layout(
            spec, self.with_state
        )
        self.n_agents = len(spec.agents)
        self.action_dim = sum(e - s for s, e in spec.action_slices.values())
        self.learn_done = termination_fn is None
        self.model = DynamicsEnsemble(
            self.state_dim + self.action_dim,
            self.state_dim + self.n_agents,  # state change and the rewards
            binary_size=self.n_agents if self.learn_done else 0,
            device=DEVICE,
            **dict(model_kwargs or {}),
        )
        # The model's training (fit_dynamics) is MAMBPO's:
        self.model_optimizer = torch.optim.Adam(self.model.parameters(), lr=model_lr)
        self.weight_decays = weight_decays
        if model_buffer_capacity is None:
            model_buffer_capacity = 4 * rollout_batch_size * rollout_length
        self.model_buffer = ModelReplayBufferMA(
            spec, model_buffer_capacity, gamma, self.with_state, DEVICE
        )

    # ----------------------- Real steps ------------------------ #

    def executed_actions(self, actions):
        """
        The joint executed action [N, joint_action_dim] of joint actions in
        the agents' format: executed_action of each agent's part.
        """
        parts = [
            executed_action(actions[:, s:e], self.spec.action_spaces[a])
            for a, (s, e) in self.spec.action_slices.items()
        ]
        return torch.cat(parts, dim=-1)

    def real_steps(self, buffer, steps):
        """
        The given steps of a ReplayBufferMA as model rows: {"states",
        "actions" (joint, the agents' format), "rewards", "next_states",
        "terminals" ([N, n_agents]), "t" ([N, 1] or None)}.
        """
        spec = self.spec
        batches = buffer.sample_from_steps(steps)

        def per_agent(name):
            return joint_actions(spec, {g: getattr(b, name) for g, b in batches.items()})

        states = per_agent("observations")
        next_states = per_agent("next_observations")
        if self.with_state:
            stored = buffer.state_buffer.sample_from_idxs(np.asarray(steps))
            states = torch.cat([states, stored.observations.reshape(len(steps), -1)], -1)
            next_states = torch.cat(
                [next_states, stored.next_observations.reshape(len(steps), -1)], -1
            )
        group, batch = next(iter(batches.items()))
        t = None
        if batch.t is not None:
            t = batch.t[:: len(spec.groups[group])]
        return {
            "states": states,
            "actions": per_agent("actions"),
            "rewards": per_agent("rewards"),
            "next_states": next_states,
            "terminals": per_agent("terminals"),
            "t": t,
        }

    def group_observations(self, states):
        """{group: [N * n_agents, obs_dim]} of model states [N, state_dim]."""
        return {
            group: self.model_buffer.group_rows(states, self.obs_slices, group)
            for group in self.spec.groups
        }

    # ------------------------- Model --------------------------- #

    def train_model(self, buffer):
        """
        Fits the dynamics ensemble on every step of the replay buffer (a
        one-step ReplayBufferMA, see fit_dynamics); returns its info.
        """
        for group, group_buffer in buffer.buffers.items():
            if group_buffer.n_step != 1:
                raise ValueError(
                    "MAMBPO learns one-step dynamics: use a buffer with n_step=1."
                )
            if group_buffer.gamma != self.gamma:
                raise ValueError(
                    f"MAMBPO's gamma ({self.gamma}) differs from the buffer's "
                    f"({group_buffer.gamma})."
                )
        real = self.real_steps(buffer, np.arange(len(buffer)))
        inputs = torch.cat([real["states"], self.executed_actions(real["actions"])], -1)
        targets = torch.cat([real["next_states"] - real["states"], real["rewards"]], -1)
        binary = real["terminals"] if self.learn_done else None
        return fit_dynamics(
            self.model,
            self.model_optimizer,
            inputs,
            targets,
            binary_targets=binary,
            weight_decays=self.weight_decays,
            **self.fit_kwargs,
        )

    # ------------------------ Rollouts ------------------------- #

    @torch.no_grad()
    def rollout(self, buffer):
        """
        rollout_batch_size branches of rollout_length steps in the model,
        from real steps of the replay buffer (sampled with replacement), with
        every learner's policy (act_tensor, explore=True); the steps go to
        the model buffer. Returns the number of steps added.
        """
        steps = np.random.randint(len(buffer), size=self.rollout_batch_size)
        start = self.real_steps(buffer, steps)
        states, t = start["states"], start["t"]
        if self.max_episode_steps is not None and t is None:
            raise ValueError(
                "max_episode_steps needs the episode step: push t to the replay buffer."
            )
        n_added = 0
        for _ in range(self.rollout_length):
            group_actions, _ = self.agent.act_tensor(
                self.group_observations(states), explore=True
            )
            actions = joint_actions(self.spec, group_actions)
            executed = self.executed_actions(actions)
            outputs, done_probs = self.model.predict(torch.cat([states, executed], -1))
            next_states = states + outputs[:, : self.state_dim]
            rewards = outputs[:, self.state_dim :]

            # Terminations per agent, and the branches' ends:
            if self.termination_fn is not None:
                terminated = self.termination_fn(
                    states.cpu().numpy(),
                    executed.cpu().numpy(),
                    next_states.cpu().numpy(),
                    None if t is None else t.cpu().numpy(),
                )
                terminated = np.asarray(terminated, dtype=bool)
                terminated = np.broadcast_to(
                    terminated.reshape(len(states), -1), (len(states), self.n_agents)
                )
                terminated = torch.as_tensor(terminated.copy(), device=states.device)
            else:
                terminated = done_probs > 0.5
            ended = terminated.any(dim=-1, keepdim=True)
            if self.max_episode_steps is not None:
                ended = ended | (t + 1 >= self.max_episode_steps)
            dones = ended.expand(-1, self.n_agents)

            self.model_buffer.add(
                states, actions, rewards, next_states, terminated.float(), dones.float()
            )
            n_added += len(states)
            alive = ~ended[:, 0]
            if not alive.any():
                break
            states = next_states[alive]
            t = None if t is None else t[alive] + 1
        return n_added

    # ------------------------ Learners ------------------------- #

    def update(self, buffer, batch_size):
        """
        One update of every learner on batch_size steps: real_ratio of them
        from the replay buffer, the rest from the model buffer (only real
        ones while it is empty). Returns the wrapper's update info.
        """
        n_model = 0
        if len(self.model_buffer) > 0:
            n_model = batch_size - int(round(batch_size * self.real_ratio))
        n_real = batch_size - n_model
        parts = []
        if n_real > 0:
            real = buffer.sample(n_real)
            for batch in real.values():
                batch.t = None  # the model steps have no t
            parts.append(real)
        if n_model > 0:
            parts.append(self.model_buffer.sample(n_model))
        if len(parts) == 1:
            batches = parts[0]
        else:
            # Real steps then model steps, in every group (the joint actions
            # line up across the groups):
            batches = {g: concat_batches([p[g] for p in parts]) for g in parts[0]}
        return self.agent.update(batches)
