from itertools import chain

import numpy as np
import torch
import torch.optim as optim

from rl_agents.common.noises import NormalNoise
from rl_agents.common.utils import (
    action_to_env,
    get_obs_shape,
    get_space_type,
    perturb_action,
    soft_update,
    to_batch,
)
from rl_agents.models.actors import DeterministicActor
from rl_agents.models.critics import QCritic

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MATD3:
    """
    TD3 for one group of agents (MATD3: TD3's twin critics, delayed actor
    updates and target policy smoothing on MADDPG,
    https://arxiv.org/abs/1802.09477 and https://arxiv.org/abs/1706.02275).

    The group's agents share the actor and the critic and are their batch
    dimension: act and estimate_value take and return one entry per agent
    [num_agents, ...]. The critic is Q(critic_observation, critic_action):
    the global state and the joint action of all agents for MADDPG (see
    MultiAgentSpec.critic_observation_space and critic_action_space), or the
    agent's own observation and action (ITD3).

    With a centralized critic, update takes the joint data explicitly: the
    joint actions of the batch's steps and the joint target actions at their
    next observations (see joint_actions and next_joint_actions, which use
    each learner's target_actions, with this learner's target policy
    smoothing on its own part). In the actor loss, the agent's new action
    replaces its own part of the joint action and the other agents' parts
    come from the buffer, as in the paper. Rows of a batch go step by step,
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
        masking=False,
        optimizer=None,
        tau=1e-2,
        actor_action="mode",
        logit_reg=0.0,
        delay=2,
        policy_update_freq=1,
        noise_target=0.2,
        noise_clip=0.5,
        policy_smoothing=True,
        noise=None,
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
            their number, what the critic sees (spec.critic_observation_space
            and spec.critic_action_space: the global state and the joint
            action for a centralized critic, else the agent's own, ITD3) and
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
        masking, optional
            Pass the action masks to the actor (the discrete heads apply them
            to their logits), by default False
        optimizer, optional
            Optimizer class for both networks, by default None (Adam)
        tau, optional
            Soft update rate of the target networks, by default 1e-2
        actor_action, optional
            Action of the actor loss Q(s, a(s)) for the relaxed actions
            (Discrete, MultiDiscrete, MultiBinary): "mode", the probabilities
            (the deterministic action, as DDPG), or "sample", a relaxed sample
            (the action with its exploration noise, as MADDPG's code: the
            reparameterized gradient of the noisy policy, SVG(0)). Box actions
            are the same with both, by default "mode"
        logit_reg, optional
            Weight of MADDPG's regulariser on the actor's output layer in the
            actor loss, logit_reg * mean(logits^2) (the logits of the relaxed
            heads, the values before the tanh for Box; the actor needs a
            logits method, see Actor.logits), by default 0 (off)
        delay, optional
            Update the actor and targets every `delay` critic updates, by default 2
        policy_update_freq, optional
            Actor steps on each delayed update, by default 1
        noise_target, optional
            Std of the target policy smoothing noise, added to the actions (Box)
            or to the logits (relaxed actions, see perturb_action), by default 0.2
        noise_clip, optional
            Clip of the target policy smoothing noise, by default 0.5
        policy_smoothing, optional
            Use target policy smoothing, by default True
        noise, optional
            Exploration noise class, built once per agent as
            noise(action_space) and added to its actions in act, with
            reset() (restarted by reset_noise); Box spaces default to
            NormalNoise (std 0.1 of the half-range; functools.partial for
            other arguments), by default None
        actor, optional
            Actor class, built as actor(observation_space, action_space,
            **actor_kwargs), by default None (DeterministicActor)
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
        self.tau = tau
        # Action of the actor loss and the regulariser on the actor's logits:
        if actor_action not in ("mode", "sample"):
            raise ValueError(
                f'actor_action must be "mode" or "sample", not {actor_action!r}.'
            )
        self.actor_action = actor_action
        self.logit_reg = logit_reg
        self.masking = masking

        # TD3 parameters (not in DDPG):
        self.delay = delay
        self.policy_update_freq = policy_update_freq
        self.noise_target = noise_target
        self.noise_clip = noise_clip
        self.policy_smoothing = policy_smoothing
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

        # Exploration noise, one per agent (Box spaces):
        if noise is None and get_space_type(self.action_space) == "Box":
            noise = NormalNoise
        self.noise = (
            None
            if noise is None
            else [noise(self.action_space) for _ in range(self.num_agents)]
        )

        # ######################## Networks ######################## #
        # The default classes or the user's, built as
        # cls(observation_space, action_space, **kwargs), the critic on what
        # it sees:
        self.actor_class = DeterministicActor if actor is None else actor
        self.critic_class = QCritic if critic is None else critic
        self.actor_kwargs = dict(actor_kwargs or {})
        self.critic_kwargs = dict(critic_kwargs or {})
        spaces = (self.observation_space, self.action_space)
        critic_spaces = (self.critic_observation_space, self.critic_action_space)
        self.actor = self.actor_class(*spaces, **self.actor_kwargs).to(DEVICE)
        if self.logit_reg > 0 and not hasattr(self.actor, "logits"):
            raise ValueError(
                "logit_reg needs an actor with a logits method (see Actor.logits)."
            )
        self.actor_target = self.actor_class(*spaces, **self.actor_kwargs).to(DEVICE)
        # TD3 has two critics:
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
        # Targets start as copies of the networks:
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target_1.load_state_dict(self.critic_1.state_dict())
        self.critic_target_2.load_state_dict(self.critic_2.state_dict())

        # Targets are only soft updated, never trained:
        self.actor_target.requires_grad_(False)
        self.critic_target_1.requires_grad_(False)
        self.critic_target_2.requires_grad_(False)

        # Optimizers (Adam by default), one for both critics:
        q_params = chain(self.critic_1.parameters(), self.critic_2.parameters())
        if optimizer is None:
            self.actor_optim = optim.Adam(self.actor.parameters(), lr=actor_lr)
            self.critic_optim = optim.Adam(q_params, lr=critic_lr)
        else:
            self.actor_optim = optimizer(self.actor.parameters(), lr=actor_lr)
            self.critic_optim = optimizer(q_params, lr=critic_lr)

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
        with each agent's exploration noise when explore (t is the step, for
        noises that decay), and the new actor hidden state: act_tensor
        on the formatted observations, as numpy.
        """
        observations = to_batch(observations, self.obs_shape, self.rec, DEVICE)
        if action_mask is not None:
            action_mask = to_batch(
                action_mask, np.shape(action_mask)[-1], self.rec, DEVICE
            )
        action, new_hidden = self.act_tensor(
            observations, hidden=hidden, action_mask=action_mask, explore=explore, t=t
        )
        return action.cpu().numpy(), new_hidden

    def act_tensor(self, observations, hidden=None, action_mask=None, explore=True, t=0):
        """
        Actions [N * num_agents, action_dim] (tensor) for observation tensors
        [N * num_agents, *obs_shape] on the device: N steps (e.g. model
        branches) of the group's agents, step by step, the agents in order
        (as ReplayBufferMA samples them), without formatting. Each agent's
        exploration noise goes on its rows (a draw per row) when explore; t
        is the step, for noises that decay. Recurrent actors take [N *
        num_agents, 1, *obs_shape] and their hidden state. Also returns the
        new actor hidden state.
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
            action = action.reshape(observations.shape[0], -1)
            if explore and self.noise is not None:
                # Each agent's noise on its rows [N, action_dim]:
                steps = action.reshape(-1, n_agents, action.shape[-1])
                noisy = [
                    noise.get_action(steps[:, j], t=t)
                    for j, noise in enumerate(self.noise)
                ]
                action = torch.stack(noisy, dim=1).reshape(action.shape)
        return action, new_hidden

    def reset_noise(self):
        """
        Restarts each agent's exploration noise at the start of episodes
        (e.g. OUNoise's process). Separate from reset, which only gives the
        hidden states.
        """
        if self.noise is not None:
            for noise in self.noise:
                noise.reset()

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
        Target actor's actions at the batch's next observations [rows,
        (seq_len,) *obs_shape] (for recurrent actors, from the hidden state
        after the first observation, see _next_actor_hidden), with target
        policy smoothing: clipped Gaussian noise on the actions, kept in the
        action bounds (Box), or on the logits of the relaxed actions (see
        perturb_action). No gradient.
        """
        with torch.no_grad():
            hidden = self._next_actor_hidden(self.actor_target, batch)
            next_actions, _ = self.actor_target.act(
                batch.next_observations, hidden=hidden
            )
            if self.policy_smoothing:
                next_actions = perturb_action(
                    next_actions, self.action_space, self._smoothing_noise
                )
        return next_actions

    def _smoothing_noise(self, x):
        """Clipped Gaussian noise shaped like x (target policy smoothing)."""
        epsilon = torch.randn_like(x) * self.noise_target
        return torch.clip(epsilon, -self.noise_clip, self.noise_clip)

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
        RecReplayBufferMA) and, every `delay` calls, actor steps and a soft
        update of the targets. With a centralized critic, joint_actions and
        next_joint_actions are the joint actions [rows, (seq_len,)
        joint_action_dim] of the batch's rows and the joint target actions
        (smoothed) at their next observations (see group_joint_actions);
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
            # Delayed actor update (TD3 improvement over DDPG):
            for _ in range(self.policy_update_freq):
                actor_loss, policy_error = self.train_actor(batch, joint_actions)

            # Delayed soft update of the targets (TD3 improvement over DDPG):
            soft_update(self.actor, self.actor_target, self.tau)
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
        }
        return train_info

    def train_critic(self, batch, joint_actions=None, next_joint_actions=None):
        """
        Critic step for both critics on the TD target
        r + gamma * (1 - terminal) * min(Q1', Q2')(s', a'), with a' the joint
        target actions (or this agent's smoothed target action), weighted by
        the PER weights. Returns the loss and the TD errors.
        """
        gammas = self._get_gammas(batch)
        weights = self._get_weights(batch)
        critic_obs, next_critic_obs = self._critic_observations(batch)
        critic_actions = batch.actions if joint_actions is None else joint_actions

        # ####################### Get target ####################### #
        with torch.no_grad():
            # Hidden states for the next critic observations (recurrent):
            next_h_critic_1 = self._next_critic_hidden(
                self.critic_target_1, batch, critic_obs, critic_actions
            )
            next_h_critic_2 = self._next_critic_hidden(
                self.critic_target_2, batch, critic_obs, critic_actions
            )
            # Target actions for the next observations (joint or own), with
            # target policy smoothing (TD3 improvement over DDPG):
            if next_joint_actions is None:
                next_actions = self.target_actions(batch)
            else:
                next_actions = next_joint_actions

            # Minimum of the two target critics (TD3 improvement over DDPG):
            next_q_1, _ = self.critic_target_1(
                next_critic_obs, next_actions, hidden=next_h_critic_1
            )
            next_q_2, _ = self.critic_target_2(
                next_critic_obs, next_actions, hidden=next_h_critic_2
            )
            next_q = torch.minimum(next_q_1, next_q_2)
            # No bootstrap after a terminal (truncations still bootstrap):
            q_target = batch.rewards + gammas * (1 - batch.terminals) * next_q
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
        Actor step maximizing Q1(s, a) with this agent's action from its actor
        (in the joint action, with the others' from the buffer), weighted by
        the PER weights. Returns the loss and the Q-values of those actions.
        """
        # Freeze the critic, so no gradients are computed for it here:
        for p in self.critic_1.parameters():
            p.requires_grad = False
        weights = self._get_weights(batch)
        critic_obs, _ = self._critic_observations(batch)

        # ################### Compute actor loss ################### #
        # The deterministic action ("mode") or a relaxed sample ("sample"):
        updated_actions, _ = self.actor.act(
            batch.observations,
            hidden=batch.h_actor,
            action_mask=self._mask(batch.action_masks),
            explore=self.actor_action == "sample",
        )
        if joint_actions is not None:
            updated_actions = self._insert_actions(joint_actions, updated_actions)
        q_values, _ = self.critic_1(
            critic_obs, updated_actions, hidden=batch.h_critic
        )
        q_values = q_values * batch.traj_masks
        actor_loss = q_values * weights
        actor_loss = -(actor_loss.sum() / batch.traj_masks.sum())
        if self.logit_reg > 0:
            # MADDPG's regulariser on the actor's output layer:
            logits = self.actor.logits(batch.observations, hidden=batch.h_actor)
            sq_logits = logits.pow(2).mean(-1, keepdim=True) * batch.traj_masks
            actor_loss = actor_loss + self.logit_reg * (
                sq_logits.sum() / batch.traj_masks.sum()
            )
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

        # Unfreeze the critic for its next update:
        for p in self.critic_1.parameters():
            p.requires_grad = True

        return (
            actor_loss.detach().to("cpu").numpy(),
            q_values.detach().to("cpu").numpy(),
        )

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
