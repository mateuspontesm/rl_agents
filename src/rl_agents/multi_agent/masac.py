from itertools import chain

import numpy as np
import torch
import torch.optim as optim

from rl_agents.common.utils import (
    action_to_env,
    default_target_entropy,
    get_obs_shape,
    get_space_type,
    soft_update,
    to_batch,
)
from rl_agents.models.actors import SoftActor
from rl_agents.models.critics import QCritic

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MASAC:
    """
    SAC for one group of agents (MASAC: SAC's soft targets, twin critics and
    automatic temperature on MADDPG's centralized critic,
    https://arxiv.org/abs/1812.05905 and https://arxiv.org/abs/1706.02275).

    The group's agents share the actor and the critics and are their batch
    dimension: act and estimate_value take and return one entry per agent
    [num_agents, ...]. The critics are Q(critic_observation, critic_action):
    the global state and the joint action of all agents (see
    MultiAgentSpec.critic_observation_space and critic_action_space), or the
    agent's own observation and action (ISAC). Box spaces use a tanh-squashed
    Gaussian actor, the discrete spaces relaxed actors (see SoftActor). The
    entropy term is SAC's: -log pi(a|s) of the action for Box, the exact
    entropy of the policy for the discrete spaces (see SAC).

    With a centralized critic, update takes the joint data explicitly: the
    joint actions of the batch's steps and the joint next actions, sampled
    from every learner's current policy at the next observations (see
    joint_actions and next_joint_actions, which use each learner's
    target_actions). The soft target uses this agent's entropy term of its
    own part of the joint next action. In the actor loss, the agent's new
    action replaces its own part of the joint action and the other agents'
    parts come from the buffer, as in MADDPG. Rows of a batch go step by step,
    the group's agents in order (as ReplayBufferMA samples them).

    Feedforward or recurrent networks: recurrent batches are sequences from
    RecReplayBufferMA, with each agent's stored hidden states (as the
    single-agent agents with RecReplayBuffer). Built for each group by
    OffPolicyWrapper, or directly.
    """

    def __init__(
        self,
        spec,
        group,
        clip_grads=True,
        clip_grads_value=0.5,
        actor_lr=3e-4,
        critic_lr=3e-4,
        alpha_lr=3e-4,
        masking=False,
        optimizer=None,
        tau=1e-2,
        alpha=0.2,
        auto_alpha=True,
        target_entropy=None,
        target_entropy_factor=0.2,
        min_alpha=None,
        max_alpha=None,
        delay=1,
        policy_update_freq=1,
        actor=None,
        actor_kwargs=None,
        critic=None,
        critic_kwargs=None,
        **kwargs,
    ):
        """
        Parameters
        ----------
        spec
            MultiAgentSpec of the task
        group
            The group of spec this learner is for: the spaces of its agents,
            their number, what the critics see (spec.critic_observation_space
            and spec.critic_action_space: the global state and the joint
            action for a centralized critic, else the agent's own, ISAC) and
            where its agents' actions are in the joint action
            (spec.action_slices)
        clip_grads, optional
            Clip gradients for actor and critic updates, by default True
        clip_grads_value, optional
            Value to clip gradients for actor and critic updates, by default 0.5
        actor_lr, optional
            Actor Learning Rate, by default 3e-4
        critic_lr, optional
            Critic Learning Rate, by default 3e-4
        alpha_lr, optional
            Learning rate of the temperature (auto_alpha), by default 3e-4
        masking, optional
            Pass the action masks to the actor (the discrete heads apply them
            to their logits), by default False
        optimizer, optional
            Optimizer class for the networks and alpha, by default None (Adam)
        tau, optional
            Soft update rate of the target critics, by default 1e-2
        alpha, optional
            Initial entropy temperature (fixed without auto_alpha), by default 0.2
        auto_alpha, optional
            Tune alpha so the policy entropy moves towards target_entropy, by
            default True
        target_entropy, optional
            Target entropy of auto_alpha (per agent), by default None:
            -action_dim for Box, target_entropy_factor times the maximum
            entropy for the discrete spaces (see default_target_entropy)
        target_entropy_factor, optional
            Fraction of the maximum entropy used as the default target for the
            discrete spaces, by default 0.2
        min_alpha, max_alpha, optional
            Bounds of alpha with auto_alpha, by default None (unbounded)
        delay, optional
            Update the actor, alpha and the targets every `delay` critic
            updates, by default 1
        policy_update_freq, optional
            Actor (and alpha) steps on each delayed update, by default 1
        actor, optional
            Actor class, built as actor(observation_space, action_space,
            **actor_kwargs), by default None (SoftActor). It needs
            act_and_evaluate and, with a centralized critic,
            get_log_prob_entropy
        actor_kwargs, optional
            Keyword arguments of the actor class, by default None
        critic, optional
            Critic class, built as critic(critic_observation_space,
            critic_action_space, **critic_kwargs), by default None (QCritic)
        critic_kwargs, optional
            Keyword arguments of the critic class, by default None
        """
        # ####################### Parameters ####################### #
        self.clip_grads = clip_grads
        self.clip_grads_value = clip_grads_value
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.alpha_lr = alpha_lr
        self.tau = tau
        self.masking = masking
        self.delay = delay
        self.policy_update_freq = policy_update_freq
        self.counter = 0
        # Last actor loss, reported on updates that skip the actor:
        self.last_actor_loss = 0
        self.last_policy_error = 0

        # Spaces of one agent of the group, and what the critic sees:
        self.spec = spec
        self.group = group
        members = spec.groups[group]
        self.observation_space = spec.observation_spaces[members[0]]
        self.action_space = spec.action_spaces[members[0]]
        self.critic_observation_space = spec.critic_observation_space(group)
        self.critic_action_space = spec.critic_action_space(group)
        self.num_agents = len(members)
        # (start, end) of each of the group's agents' action in the joint action:
        self.action_slices = [spec.action_slices[a] for a in members]
        self.obs_shape = get_obs_shape(self.observation_space)
        self.critic_obs_shape = get_obs_shape(self.critic_observation_space)

        # Entropy temperature, kept as log_alpha so it stays positive:
        self.auto_alpha = auto_alpha
        self.log_alpha = torch.tensor(
            np.log(alpha), dtype=torch.float32, requires_grad=auto_alpha, device=DEVICE
        )
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        if target_entropy is None and auto_alpha:
            target_entropy = default_target_entropy(
                self.action_space, target_entropy_factor
            )
        self.target_entropy = target_entropy
        # Entropy term: the exact entropy for the discrete spaces (relaxed
        # actions), -log pi(a|s) of the action for Box:
        self.exact_entropy = get_space_type(self.action_space) != "Box"

        # ######################## Networks ######################## #
        # The default classes or the user's, built as
        # cls(observation_space, action_space, **kwargs), the critics on what
        # they see:
        self.actor_class = SoftActor if actor is None else actor
        self.critic_class = QCritic if critic is None else critic
        self.actor_kwargs = dict(actor_kwargs or {})
        self.critic_kwargs = dict(critic_kwargs or {})
        spaces = (self.observation_space, self.action_space)
        critic_spaces = (self.critic_observation_space, self.critic_action_space)
        self.actor = self.actor_class(*spaces, **self.actor_kwargs).to(DEVICE)
        # SAC has two critics and their targets (no target actor):
        self.critic_1 = self.critic_class(*critic_spaces, **self.critic_kwargs).to(
            DEVICE
        )
        self.critic_2 = self.critic_class(*critic_spaces, **self.critic_kwargs).to(
            DEVICE
        )
        self.critic_target_1 = self.critic_class(
            *critic_spaces, **self.critic_kwargs
        ).to(DEVICE)
        self.critic_target_2 = self.critic_class(
            *critic_spaces, **self.critic_kwargs
        ).to(DEVICE)
        # estimate_value uses the first critic:
        self.critic = self.critic_1
        # Recurrent networks return an initial hidden state; with either one,
        # the data comes in sequences [rows, seq_len, ...] (RecReplayBufferMA):
        self.rec_actor = self.actor.init_state(1) is not None
        self.rec_critic = self.critic_1.init_state(1) is not None
        self.rec = self.rec_actor or self.rec_critic

        # ################## Optimization details ################## #
        # Targets start as copies of the critics:
        self.critic_target_1.load_state_dict(self.critic_1.state_dict())
        self.critic_target_2.load_state_dict(self.critic_2.state_dict())

        # Targets are only soft updated, never trained:
        self.critic_target_1.requires_grad_(False)
        self.critic_target_2.requires_grad_(False)

        # Optimizers (Adam by default), one for both critics:
        optimizer = optim.Adam if optimizer is None else optimizer
        q_params = chain(self.critic_1.parameters(), self.critic_2.parameters())
        self.actor_optim = optimizer(self.actor.parameters(), lr=actor_lr)
        self.critic_optim = optimizer(q_params, lr=critic_lr)
        self.alpha_optim = (
            optimizer([self.log_alpha], lr=alpha_lr) if auto_alpha else None
        )

    @property
    def alpha(self):
        """Entropy temperature."""
        return self.log_alpha.exp()

    def reset(self):
        """
        Initial hidden states (h_actor, h_critic) of the group's agents (None
        for feedforward networks).
        """
        return (
            self.actor.init_state(self.num_agents),
            self.critic.init_state(self.num_agents),
        )

    def act(self, observations, hidden=None, action_mask=None, explore=True, t=0):
        """
        Actions [num_agents, action_dim] (in the agents' format, see
        action_to_env) for the group's observations [num_agents, *obs_shape],
        sampled from the policy when explore (else its mode), and the new
        actor hidden state: act_tensor on the formatted observations,
        as numpy. t is not used (no exploration noise).
        """
        observations = to_batch(observations, self.obs_shape, self.rec, DEVICE)
        if action_mask is not None:
            action_mask = to_batch(
                action_mask, np.shape(action_mask)[-1], self.rec, DEVICE
            )
        action, new_hidden = self.act_tensor(
            observations, hidden=hidden, action_mask=action_mask, explore=explore
        )
        return action.cpu().numpy(), new_hidden

    def act_tensor(self, observations, hidden=None, action_mask=None, explore=True, t=0):
        """
        Actions [N * num_agents, action_dim] (tensor) for observation tensors
        [N * num_agents, *obs_shape] on the device: N steps (e.g. model
        branches) of the group's agents, step by step, the agents in order
        (as ReplayBufferMA samples them), without formatting; sampled from
        the policy when explore. Recurrent actors take [N * num_agents, 1,
        *obs_shape] and their hidden state. Also returns the new actor hidden
        state. t is not used.
        """
        if self.rec_actor and hidden is None:
            raise ValueError("The actor is recurrent: pass its hidden state")
        n_agents = self.num_agents
        if observations.shape[0] % n_agents:
            raise ValueError(
                f"act_tensor takes N steps of the group's {n_agents} agents: "
                f"got {observations.shape[0]} rows."
            )
        with torch.no_grad():
            action, new_hidden = self.actor.act(
                observations,
                hidden=hidden,
                action_mask=self._mask(action_mask),
                explore=explore,
            )
        return action.reshape(observations.shape[0], -1), new_hidden

    def estimate_value(self, critic_observations, critic_actions, hidden=None):
        """
        Q-values [num_agents] (first critic) of what the critic sees, [num_agents,
        *critic_obs_shape] and [num_agents, critic_action_dim], and the new
        critic hidden state.
        """
        if self.rec_critic and hidden is None:
            raise ValueError("The critic is recurrent: pass its hidden state")
        with torch.no_grad():
            critic_observations = to_batch(
                critic_observations, self.critic_obs_shape, self.rec, DEVICE
            )
            critic_actions = to_batch(
                critic_actions, np.shape(critic_actions)[-1], self.rec, DEVICE
            )
            value, new_hidden = self.critic(
                critic_observations, critic_actions, hidden=hidden
            )
        return value.reshape(self.num_agents).cpu().numpy(), new_hidden

    def target_actions(self, batch):
        """
        Actions sampled from the current policy at the batch's next
        observations [rows, (seq_len,) *obs_shape] (SAC has no target actor;
        for recurrent actors, from the hidden state after the first
        observation, see _next_actor_hidden), for the joint next actions. No
        gradient.
        """
        with torch.no_grad():
            hidden = self._next_actor_hidden(self.actor, batch)
            next_actions, _ = self.actor.act(
                batch.next_observations, hidden=hidden, explore=True
            )
        return next_actions

    def transform_action_for_env(self, action):
        """
        Actions [num_agents, action_dim] in the format of the env, one per
        agent (see action_to_env; an actor with its own
        transform_action_for_env is used instead).
        """
        transform = getattr(self.actor, "transform_action_for_env", None)
        if transform is not None:
            return transform(action)
        return action_to_env(action, self.action_space)

    def update(self, batch, joint_actions=None, next_joint_actions=None):
        """
        A critic step on a group's batch from ReplayBufferMA (or
        RecReplayBufferMA) and, every `delay` calls, actor and alpha steps
        and a soft update of the target critics. With a centralized critic,
        joint_actions and next_joint_actions are the joint actions [rows,
        (seq_len,) joint_action_dim] of the batch's rows and the joint next
        actions sampled from the current policies (see group_joint_actions);
        without, they are None and the critics see the agent's own action.
        """
        self.counter += 1
        actor_loss = self.last_actor_loss
        policy_error = self.last_policy_error

        # Train networks:
        critic_loss, td_error = self.train_critic(
            batch, joint_actions, next_joint_actions
        )
        if self.counter % self.delay == 0:
            for _ in range(self.policy_update_freq):
                actor_loss, policy_error = self.train_actor(batch, joint_actions)

            # Soft update of the target critics:
            soft_update(self.critic_1, self.critic_target_1, self.tau)
            soft_update(self.critic_2, self.critic_target_2, self.tau)
            # Keep the actor loss for the updates that skip the actor:
            self.last_actor_loss = actor_loss
            self.last_policy_error = policy_error

        train_info = {
            "critic_loss": critic_loss,
            "actor_loss": actor_loss,
            "td_error": td_error,
            "policy_error": policy_error,
            "alpha": self.alpha.item(),
        }
        return train_info

    def train_critic(self, batch, joint_actions=None, next_joint_actions=None):
        """
        Critic step for both critics on the soft TD target
        r + gamma * (1 - terminal) * (min(Q1', Q2')(s', a') + alpha * H(o_i', a_i'))
        with a' the joint next actions (or this agent's next action) sampled
        from the current policies, a_i' this agent's part and H the entropy
        term (see SAC), weighted by the PER weights. Returns the loss and the TD errors.
        """
        gammas = self._get_gammas(batch)
        weights = self._get_weights(batch)
        critic_obs, next_critic_obs = self._critic_observations(batch)
        critic_actions = batch.actions if joint_actions is None else joint_actions

        # ####################### Get target ####################### #
        with torch.no_grad():
            # Hidden states for the next observations sequences (recurrent):
            next_h_actor = self._next_actor_hidden(self.actor, batch)
            next_h_critic_1 = self._next_critic_hidden(
                self.critic_target_1, batch, critic_obs, critic_actions
            )
            next_h_critic_2 = self._next_critic_hidden(
                self.critic_target_2, batch, critic_obs, critic_actions
            )
            if next_joint_actions is None:
                # This agent's next actions, sampled from the current policy:
                next_actions, next_log_probs, next_entropy, _ = (
                    self.actor.act_and_evaluate(
                        batch.next_observations, hidden=next_h_actor, explore=True
                    )
                )
            else:
                # Log probabilities and entropies of this agent's part of the
                # joint next actions (next action masks are not stored):
                next_actions = next_joint_actions
                next_log_probs, next_entropy, _ = self.actor.get_log_prob_entropy(
                    batch.next_observations,
                    self._own_actions(next_joint_actions),
                    hidden=next_h_actor,
                )
            next_entropy = self._entropy_term(next_log_probs, next_entropy)
            # Minimum of the two target critics:
            next_q_1, _ = self.critic_target_1(
                next_critic_obs, next_actions, hidden=next_h_critic_1
            )
            next_q_2, _ = self.critic_target_2(
                next_critic_obs, next_actions, hidden=next_h_critic_2
            )
            next_q = torch.minimum(next_q_1, next_q_2)
            # No bootstrap after a terminal (truncations still bootstrap):
            q_target = batch.rewards + gammas * (1 - batch.terminals) * (
                next_q + self.alpha * next_entropy
            )
        # ########################################################## #

        # ###################### Compute loss ###################### #
        q_values_1, _ = self.critic_1(critic_obs, critic_actions, hidden=batch.h_critic)
        q_values_2, _ = self.critic_2(critic_obs, critic_actions, hidden=batch.h_critic)

        # Mean over the real steps; TD error reported for PER:
        td_error_1 = (q_values_1 - q_target) * batch.traj_masks
        td_error_2 = (q_values_2 - q_target) * batch.traj_masks
        sq_error_1 = td_error_1.pow(2) * weights
        sq_error_2 = td_error_2.pow(2) * weights
        critic_loss_1 = 0.5 * (sq_error_1.sum() / batch.traj_masks.sum())
        critic_loss_2 = 0.5 * (sq_error_2.sum() / batch.traj_masks.sum())
        critic_loss = critic_loss_1 + critic_loss_2
        # The smaller error in magnitude of the two critics (for the priorities):
        td_error = torch.minimum(td_error_1.abs(), td_error_2.abs())
        # ########################################################## #

        # ##################### Update critics ##################### #
        self.critic_optim.zero_grad()
        critic_loss.backward()
        q_params = chain(self.critic_1.parameters(), self.critic_2.parameters())
        if self.clip_grads:
            torch.nn.utils.clip_grad_norm_(q_params, self.clip_grads_value)
        self.critic_optim.step()

        return (
            critic_loss.detach().to("cpu").numpy(),
            td_error.detach().to("cpu").numpy(),
        )

    def train_actor(self, batch, joint_actions=None):
        """
        Actor step minimizing -alpha * H(s, a) - min(Q1, Q2)(s, a) with this
        agent's action sampled from its actor (reparameterized; in the joint
        action, with the others' from the buffer), weighted by the PER
        weights, then an alpha step with the same entropy terms when
        auto_alpha (H: the entropy term, see SAC). Returns the loss and the
        Q-values of those actions.
        """
        # Freeze the critics, so no gradients are computed for them here:
        self.critic_1.requires_grad_(False)
        self.critic_2.requires_grad_(False)
        weights = self._get_weights(batch)
        traj_masks = batch.traj_masks
        critic_obs, _ = self._critic_observations(batch)

        # ################### Compute actor loss ################### #
        actions, log_probs, entropy, _ = self.actor.act_and_evaluate(
            batch.observations,
            hidden=batch.h_actor,
            action_mask=self._mask(batch.action_masks),
            explore=True,
        )
        entropy = self._entropy_term(log_probs, entropy)
        if joint_actions is not None:
            actions = self._insert_actions(joint_actions, actions)
        # Minimum Q-value of the two critics for the policy actions:
        q_values_1, _ = self.critic_1(critic_obs, actions, hidden=batch.h_critic)
        q_values_2, _ = self.critic_2(critic_obs, actions, hidden=batch.h_critic)
        q_values = torch.minimum(q_values_1, q_values_2) * traj_masks

        actor_loss = (-self.alpha.detach() * entropy * traj_masks - q_values) * weights
        actor_loss = actor_loss.sum() / traj_masks.sum()
        # ########################################################## #

        # ###################### Update actor ###################### #
        self.actor_optim.zero_grad()
        actor_loss.backward()
        if self.clip_grads:
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.clip_grads_value
            )
        self.actor_optim.step()
        # ########################################################## #

        # Unfreeze the critics for their next update:
        self.critic_1.requires_grad_(True)
        self.critic_2.requires_grad_(True)

        # ###################### Update alpha ###################### #
        if self.auto_alpha:
            self.train_alpha(entropy.detach(), traj_masks)

        return (
            actor_loss.detach().to("cpu").numpy(),
            q_values.detach().to("cpu").numpy(),
        )

    def _entropy_term(self, log_probs, entropy):
        """
        The entropy term of the losses: the exact entropy for the discrete
        spaces, -log pi(a|s) of the action for Box.
        """
        return entropy if self.exact_entropy else -log_probs

    def train_alpha(self, entropy, traj_masks):
        """
        Temperature step moving the policy entropy (the entropy terms of the
        actor step) towards target_entropy, then the min_alpha / max_alpha
        bounds.
        """
        entropy_gap = (self.target_entropy - entropy) * traj_masks
        alpha_loss = -(self.log_alpha * entropy_gap).sum() / traj_masks.sum()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()
        with torch.no_grad():
            low = None if self.min_alpha is None else float(np.log(self.min_alpha))
            high = None if self.max_alpha is None else float(np.log(self.max_alpha))
            if low is not None or high is not None:
                self.log_alpha.clamp_(min=low, max=high)

    def _insert_actions(self, joint_actions, actions):
        """
        The joint actions [rows, (seq_len,) joint_action_dim] with each row's
        agent part replaced by its action [rows, (seq_len,) action_dim] (rows
        go step by step, the group's agents in order).
        """
        joint = joint_actions.detach().clone()
        n = self.num_agents
        for j, (start, end) in enumerate(self.action_slices):
            joint[j::n, ..., start:end] = actions[j::n]
        return joint

    def _own_actions(self, joint_actions):
        """
        Each row's agent part [rows, (seq_len,) action_dim] of the joint
        actions [rows, (seq_len,) joint_action_dim] (rows go step by step, the
        group's agents in order).
        """
        n = self.num_agents
        start, end = self.action_slices[0]
        own = joint_actions.new_zeros(*joint_actions.shape[:-1], end - start)
        for j, (start, end) in enumerate(self.action_slices):
            own[j::n] = joint_actions[j::n, ..., start:end]
        return own

    def _next_actor_hidden(self, actor, batch):
        """
        Hidden state of actor for the batch's next_observations sequence: one
        step on the first observation from the stored initial hidden state
        (None for feedforward networks).
        """
        if not self.rec:
            return None
        _, hidden = actor.act(batch.observations[:, :1], hidden=batch.h_actor)
        return hidden

    def _next_critic_hidden(self, critic, batch, critic_obs, critic_actions):
        """
        Hidden state of critic for the next critic observations: one step on
        the first critic observation and action from the stored initial
        hidden state (None for feedforward networks).
        """
        if not self.rec:
            return None
        _, hidden = critic(
            critic_obs[:, :1], critic_actions[:, :1], hidden=batch.h_critic
        )
        return hidden

    def _critic_observations(self, batch):
        """What the critic sees, now and next: critic_observations, or observations."""
        if getattr(batch, "critic_observations", None) is None:
            return batch.observations, batch.next_observations
        return batch.critic_observations, batch.next_critic_observations

    def _mask(self, action_mask):
        """The action masks for the actor (None without masking)."""
        return action_mask if self.masking else None

    def _get_gammas(self, batch):
        """
        Per-sample discounts (gamma**n for n-step), filled by the replay
        buffers: the discount factor is a buffer argument.
        """
        if batch.gammas is None:
            raise ValueError(
                "The batch has no gammas: the discount factor is set in the replay "
                "buffer (gamma=...), which fills batch.gammas."
            )
        return batch.gammas

    def _get_weights(self, batch):
        """PER importance sampling weights, or 1 without them."""
        return 1 if batch.weights is None else batch.weights

    def get_model(self):
        """
        The actor's class and keyword arguments ("actor_class",
        "actor_kwargs") and weights ("state_dict"), to save it and rebuild it
        later (load_actor, or load_actor_state on a learner built the same way).
        """
        return {
            "actor_class": self.actor_class,
            "actor_kwargs": dict(self.actor_kwargs),
            "state_dict": self.actor.state_dict(),
        }

    def update_lr(self, fraction):
        """Set both learning rates to fraction of their initial value."""
        self.actor_optim.param_groups[0]["lr"] = fraction * self.actor_lr
        self.critic_optim.param_groups[0]["lr"] = fraction * self.critic_lr

    def load_actor_state(self, state_dict):
        """Load actor weights, such as get_model()["state_dict"]."""
        self.actor.load_state_dict(state_dict)
