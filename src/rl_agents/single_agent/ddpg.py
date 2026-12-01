from pathlib import Path

import numpy as np
import torch
import torch.autograd
import torch.optim as optim

from rl_agents.common.noises import NormalNoise
from rl_agents.common.utils import (
    get_space_type,
    soft_update,
    to_batch,
    to_numpy_action,
)
from rl_agents.models.actors import DeterministicActor
from rl_agents.models.critics import QCritic
from rl_agents.single_agent.base_agent import BaseAgent

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DDPG(BaseAgent):
    """
    Deep Deterministic Policy Gradient (https://arxiv.org/abs/1509.02971).

    Off-policy actor-critic with a deterministic actor, one critic and soft
    target updates. Discrete and MultiBinary spaces use relaxed (Gumbel-Softmax
    / RelaxedBernoulli) actors. Supports feedforward and recurrent (GRU/LSTM)
    networks; recurrent batches come from RecReplayBuffer.
    """

    def __init__(
        self,
        spec,
        clip_grads=True,
        clip_grads_value=0.5,
        actor_lr=3e-4,
        critic_lr=3e-4,
        masking=False,
        optimizer=None,
        tau=1e-2,
        actor_action="mode",
        logit_reg=0.0,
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
            EnvSpec: the spaces of a single env and the number of envs (see
            EnvSpec.from_env)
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
        noise, optional
            Exploration noise added to the actions in act (act_tensor), with
            reset(rows=None) (restarted by reset_noise); Box spaces default to
            NormalNoise(action_space) (std 0.1 of the half-range, as TD3), by
            default None
        actor, optional
            Actor class, built as actor(observation_space, action_space,
            **actor_kwargs), by default None (DeterministicActor)
        actor_kwargs, optional
            Keyword arguments of the actor class. For DeterministicActor:
            actor_width, rec, rec_type, rec_first, d2rl, activation_func,
            actor_extractor, cnn and normalize_images (see DeterministicActor), by
            default None (its defaults)
        critic, optional
            Critic class, built as critic(observation_space, action_space,
            **critic_kwargs), by default None (QCritic)
        critic_kwargs, optional
            Keyword arguments of the critic class. For QCritic: as for
            DeterministicActor, with critic_width and critic_extractor, by
            default None (its defaults)
        """

        # ########################################################## #
        #                       Get Information                      #
        # ########################################################## #

        # Spaces and number of envs (see BaseAgent):
        super().__init__(spec, masking=masking, **kwargs)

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
        # Exploration noise (set below for Box spaces when None):
        self.noise = noise

        # Default exploration noise for continuous actions:
        if get_space_type(self.action_space) == "Box" and self.noise is None:
            self.noise = NormalNoise(action_space=self.action_space)
        # ########################################################## #

        # ########################################################## #
        #                        Build Models                        #
        # ########################################################## #

        # Networks: the default classes or the user's, built as
        # cls(observation_space, action_space, **kwargs):
        self.actor_class = DeterministicActor if actor is None else actor
        self.critic_class = QCritic if critic is None else critic
        self.actor_kwargs = dict(actor_kwargs or {})
        self.critic_kwargs = dict(critic_kwargs or {})
        spaces = (self.observation_space, self.action_space)
        self.actor = self.actor_class(*spaces, **self.actor_kwargs).to(DEVICE)
        if self.logit_reg > 0 and not hasattr(self.actor, "logits"):
            raise ValueError(
                "logit_reg needs an actor with a logits method (see Actor.logits)."
            )
        self.actor_target = self.actor_class(*spaces, **self.actor_kwargs).to(DEVICE)
        self.critic = self.critic_class(*spaces, **self.critic_kwargs).to(DEVICE)
        self.critic_target = self.critic_class(*spaces, **self.critic_kwargs).to(DEVICE)
        # Recurrent networks return an initial hidden state; with either one,
        # the data comes in sequences [batch, seq_len, ...]:
        self.rec_actor = self.actor.init_state(1) is not None
        self.rec_critic = self.critic.init_state(1) is not None
        self.rec = self.rec_actor or self.rec_critic

        # ################## Optimization details ################## #
        # Targets start as copies of the networks:
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Targets are only soft updated, never trained:
        self.actor_target.requires_grad_(False)
        self.critic_target.requires_grad_(False)

        # Optimizers (Adam by default):
        if optimizer is None:
            self.actor_optim = optim.Adam(self.actor.parameters(), lr=actor_lr)
            self.critic_optim = optim.Adam(self.critic.parameters(), lr=critic_lr)
        else:
            self.actor_optim = optimizer(self.actor.parameters(), lr=actor_lr)
            self.critic_optim = optimizer(self.critic.parameters(), lr=critic_lr)
        # ########################################################## #

    def act(self, state, hidden=None, action_mask=None, explore=True, t=0):
        """
        Action and new actor hidden state, as BaseAgent.act, with the
        exploration noise added when explore (t is the step, for noises that
        decay; see act_tensor).
        """
        state = self._obs_to_batch(state)
        action, new_hidden = self.act_tensor(state, hidden, action_mask, explore, t)
        return to_numpy_action(action, self.is_vector_env), new_hidden

    def act_tensor(self, states, hidden=None, action_mask=None, explore=True, t=0):
        """
        Actions [N, action_dim] (tensor) and new actor hidden state, as
        BaseAgent.act_tensor, with the exploration noise added when explore
        (a draw per row, clipped to the bounds; t is the step, for noises
        that decay).
        """
        action, new_hidden = super().act_tensor(states, hidden, action_mask, explore)
        if explore and self.noise is not None:
            action = self.noise.get_action(action, t=t)
        return action, new_hidden

    def reset_noise(self, rows=None):
        """
        Restarts the exploration noise at the start of episodes (e.g.
        OUNoise's process): every env, or the rows given (indices or a
        boolean mask of the envs whose episode ended, for vector envs).
        Separate from reset, which only gives the hidden states.
        """
        if self.noise is not None:
            self.noise.reset(rows)

    def estimate_value(self, state, action, hidden=None):
        """
        Q-value of a state and action (single env or [num_envs, dim]), and the
        new critic hidden state.
        """
        if self.rec_critic and hidden is None:
            raise ValueError("The critic is recurrent: pass its hidden state")
        with torch.no_grad():
            state = self._obs_to_batch(state)
            action = to_batch(action, self.num_actions, self.rec, DEVICE)
            value, new_hidden = self.critic(state, action, hidden=hidden)
            value = value.squeeze().to("cpu").numpy()
        return value, new_hidden

    def update(self, batch):
        """
        One critic and one actor step on a batch from the replay buffer, then
        a soft update of the targets. Batches are [batch, (seq_len,) dim] with
        traj_masks marking real steps.
        """
        # Initial hidden states from the buffer (None for feedforward networks):
        h_actor = batch.h_actor
        h_critic = batch.h_critic

        # Train networks:
        critic_loss, td_error = self.train_critic(batch, h_actor, h_critic)
        actor_loss, policy_error = self.train_actor(batch, h_actor, h_critic)

        # Soft update of the target networks:
        soft_update(self.actor, self.actor_target, self.tau)
        soft_update(self.critic, self.critic_target, self.tau)

        train_info = {
            "critic_loss": critic_loss,
            "actor_loss": actor_loss,
            "td_error": td_error,
            "policy_error": policy_error,
        }
        return train_info

    def train_critic(self, batch, h_actor=None, h_critic=None):
        """
        Critic step on the TD target r + gamma * (1 - terminal) * Q'(s', mu'(s')),
        weighted by the PER weights. Returns the loss and the TD errors.
        """
        gammas = self._get_gammas(batch)
        weights = self._get_weights(batch)

        # ####################### Get target ####################### #
        with torch.no_grad():
            # Hidden states for the next_observations sequence:
            next_h_actor, next_h_critic = (
                self._get_next_hidden(batch, h_actor, h_critic)
                if self.rec
                else [None, None]
            )
            # Target actions and Q-values for the next observations:
            next_actions, _ = self.actor_target.act(
                batch.next_observations,
                hidden=next_h_actor,
            )
            next_q, _ = self.critic_target(
                batch.next_observations, next_actions, hidden=next_h_critic
            )
            # No bootstrap after a terminal (truncations still bootstrap):
            q_target = batch.rewards + gammas * (1 - batch.terminals) * next_q
        # ########################################################## #

        # ###################### Compute loss ###################### #
        q_values, _ = self.critic(
            batch.observations,
            batch.actions,
            hidden=h_critic,
        )
        # Mean over the real (unpadded) steps:

        td_error = (q_target - q_values) * batch.traj_masks
        critic_sq_error = td_error.pow(2) * weights
        critic_loss = 0.5 * (critic_sq_error.sum() / batch.traj_masks.sum())
        # ########################################################## #

        # ###################### Update critic ##################### #
        self.critic_optim.zero_grad()
        critic_loss.backward()
        if self.clip_grads:
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.clip_grads_value
            )
        self.critic_optim.step()

        return (
            critic_loss.detach().to("cpu").numpy(),
            td_error.detach().to("cpu").numpy(),
        )

    def train_actor(self, batch, h_actor=None, h_critic=None):
        """
        Actor step maximizing Q(s, mu(s)), weighted by the PER weights.
        Returns the loss and the Q-values of the policy actions.
        """
        # Freeze the critic, so no gradients are computed for it here:
        for p in self.critic.parameters():
            p.requires_grad = False
        weights = self._get_weights(batch)

        # ################### Compute actor loss ################### #
        # The deterministic action ("mode") or a relaxed sample ("sample"):
        updated_actions, _ = self.actor.act(
            batch.observations,
            hidden=h_actor,
            action_mask=self._mask(batch.action_masks),
            explore=self.actor_action == "sample",
        )
        q_values, _ = self.critic(
            batch.observations,
            updated_actions,
            hidden=h_critic,
        )
        q_values = q_values * batch.traj_masks
        actor_loss = q_values * weights
        actor_loss = -(actor_loss.sum() / batch.traj_masks.sum())
        if self.logit_reg > 0:
            # MADDPG's regulariser on the actor's output layer:
            logits = self.actor.logits(batch.observations, hidden=h_actor)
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
        for p in self.critic.parameters():
            p.requires_grad = True

        return (
            actor_loss.detach().to("cpu").numpy(),
            q_values.detach().to("cpu").numpy(),
        )

    def _get_next_hidden(self, batch, h_actor, h_critic):
        """
        Hidden states for the next_observations sequence: one step of the
        target networks on the first observation, from the initial hidden states.
        """
        first_obs = batch.observations[:, :1]
        first_actions = batch.actions[:, :1]
        _, next_h_actor = self.actor_target.act(first_obs, hidden=h_actor)
        _, next_h_critic = self.critic_target(
            first_obs, first_actions, hidden=h_critic
        )
        return next_h_actor, next_h_critic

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
