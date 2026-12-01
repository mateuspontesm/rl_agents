from pathlib import Path

import numpy as np
import torch
import torch.autograd
import torch.nn as nn
import torch.optim as optim

from rl_agents.models.actors import StochasticActor
from rl_agents.models.critics import ValueCritic
from rl_agents.single_agent.base_agent import BaseAgent

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class A2C(BaseAgent):
    """
    Advantage Actor-Critic (https://arxiv.org/abs/1602.01783).

    On-policy actor-critic with a single full-batch update per batch. Supports
    feedforward and recurrent (GRU/LSTM) networks; recurrent batches are padded
    sequences and traj_masks marks the real steps.
    """

    def __init__(
        self,
        spec,
        clip_grads=True,
        clip_grads_value=0.5,
        actor_lr=3e-4,
        critic_lr=3e-4,
        normalize_adv=False,
        masking=False,
        entropy_coef=0.01,
        optimizer=None,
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
        normalize_adv, optional
            Normalize the advantages of the batch, by default False
        masking, optional
            Pass the action masks to the actor (the discrete heads apply them
            to their logits), by default False
        entropy_coef, optional
            Coefficient for entropy loss, by default 0.01
        optimizer, optional
            Optimizer class for both networks, by default None (Adam)
        actor, optional
            Actor class, built as actor(observation_space, action_space,
            **actor_kwargs), by default None (StochasticActor)
        actor_kwargs, optional
            Keyword arguments of the actor class. For StochasticActor:
            actor_width, rec, rec_type, rec_first, d2rl, activation_func,
            actor_extractor, cnn and normalize_images (see StochasticActor), by
            default None (its defaults)
        critic, optional
            Critic class, built as critic(observation_space, action_space,
            **critic_kwargs), by default None (ValueCritic)
        critic_kwargs, optional
            Keyword arguments of the critic class. For ValueCritic: as for
            StochasticActor, with critic_width and critic_extractor, by
            default None (its defaults)
        """
        # Spaces and number of envs (see BaseAgent):
        super().__init__(spec, masking=masking, **kwargs)

        # Save parameters:
        self.entropy_coef = entropy_coef
        self.clip_grads = clip_grads
        self.clip_grads_value = clip_grads_value
        self.normalize_adv = normalize_adv
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr

        # Networks: the default classes or the user's, built as
        # cls(observation_space, action_space, **kwargs):
        self.actor_class = StochasticActor if actor is None else actor
        self.critic_class = ValueCritic if critic is None else critic
        self.actor_kwargs = dict(actor_kwargs or {})
        self.critic_kwargs = dict(critic_kwargs or {})
        self.actor = self.actor_class(
            self.observation_space, self.action_space, **self.actor_kwargs
        ).to(DEVICE)
        self.critic = self.critic_class(
            self.observation_space, self.action_space, **self.critic_kwargs
        ).to(DEVICE)
        # Recurrent networks return an initial hidden state; with either one,
        # the data comes in sequences [batch, seq_len, ...]:
        self.rec_actor = self.actor.init_state(1) is not None
        self.rec_critic = self.critic.init_state(1) is not None
        self.rec = self.rec_actor or self.rec_critic

        # Optimizers (Adam by default):
        if optimizer is None:
            self.actor_optim = optim.Adam(self.actor.parameters(), lr=actor_lr)
            self.critic_optim = optim.Adam(self.critic.parameters(), lr=critic_lr)
        else:
            self.actor_optim = optimizer(self.actor.parameters(), lr=actor_lr)
            self.critic_optim = optimizer(self.critic.parameters(), lr=critic_lr)

    def estimate_value(self, state, hidden=None):
        """
        Value of a state [*obs_shape] (single env) or [num_envs, *obs_shape],
        and the new critic hidden state.
        """
        if self.rec_critic and hidden is None:
            raise ValueError("The critic is recurrent: pass its hidden state")

        with torch.no_grad():
            state = self._obs_to_batch(state)
            value, new_hidden = self.critic(state, hidden=hidden)
            value = value.squeeze().to("cpu").numpy()
        return value, new_hidden

    def get_log_prob_entropy(self, state, action, hidden=None, action_mask=None):
        """
        Log probability and entropy of the actions for the states (no gradient).
        """
        with torch.no_grad():
            state = torch.from_numpy(state).float().to(DEVICE)
            log_probs, entropy, new_hidden = self.actor.get_log_prob_entropy(
                state, action, hidden=hidden, action_mask=self._mask(action_mask)
            )
        return log_probs, entropy, new_hidden

    def update(self, batch):
        """
        A2C update on a batch from the on-policy buffer: one critic step on the
        returns and one actor step on the advantages. Batches are
        [batch, (seq_len,) dim] with traj_masks marking real steps.
        """
        # Initial hidden states from the buffer (None for feedforward networks):
        h_actor = batch.h_actor
        h_critic = batch.h_critic
        traj_masks = batch.traj_masks

        # ####################### Critic loss ###################### #
        values, _ = self.critic(batch.observations, hidden=h_critic)
        assert (
            values.shape == batch.returns.shape
        ), f"Incompatible shapes in critic loss, got {values.shape} and {batch.returns.shape}"
        critic_error = (values - batch.returns) * traj_masks
        # Mean over the real (unpadded) steps:
        critic_loss = 0.5 * (critic_error.pow(2).sum() / traj_masks.sum())

        # Update critic:
        self.critic_optim.zero_grad()
        critic_loss.backward()
        if self.clip_grads:
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.clip_grads_value
            )
        self.critic_optim.step()

        # ######################## Actor loss ###################### #
        advantages = batch.advantages
        if self.normalize_adv:
            adv_mean = advantages[traj_masks != 0].flatten().mean()
            adv_std = advantages[traj_masks != 0].flatten().std()
            advantages = (advantages - adv_mean) / (adv_std + 1e-8)

        # Log probs and entropy of the actions taken:
        log_probs, entropy, _ = self.actor.get_log_prob_entropy(
            batch.observations,
            batch.actions,
            action_mask=self._mask(batch.action_masks),
            hidden=h_actor,
        )
        # Zero the padded steps:
        if self.rec:
            log_probs[traj_masks == 0] = 0.0
            entropy[traj_masks == 0] = 0.0

        # Policy gradient loss and entropy bonus:
        assert (
            log_probs.shape == advantages.shape
        ), f"Incompatible shapes in policy loss. Got {log_probs.shape} and {advantages.shape}"
        pg_loss = -(advantages * log_probs * traj_masks).sum() / traj_masks.sum()
        entropy_loss = entropy.nansum() / traj_masks.sum()
        actor_loss = pg_loss - (self.entropy_coef * entropy_loss)
        assert not actor_loss.isnan().any(), "NaN detected in actor loss"

        # Update actor:
        self.actor_optim.zero_grad()
        actor_loss.backward()
        if self.clip_grads:
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.clip_grads_value
            )
        self.actor_optim.step()

        train_info = {
            "critic_loss": critic_loss.detach().to("cpu").numpy(),
            "actor_loss": actor_loss.detach().to("cpu").numpy(),
        }
        return train_info

