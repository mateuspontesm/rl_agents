from itertools import chain

import numpy as np
import torch
import torch.optim as optim

from rl_agents.common.utils import (
    default_target_entropy,
    get_space_type,
    soft_update,
    to_batch,
)
from rl_agents.models.actors import SoftActor
from rl_agents.models.critics import QCritic
from rl_agents.single_agent.base_agent import BaseAgent

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SAC(BaseAgent):
    """
    Soft Actor-Critic (https://arxiv.org/abs/1812.05905).

    Off-policy maximum entropy actor-critic with two critics, soft target
    updates and an automatic entropy temperature (alpha). Box spaces use a
    tanh-squashed Gaussian actor; Discrete, MultiDiscrete and MultiBinary
    spaces use relaxed (Gumbel-Softmax / RelaxedBernoulli) actors, whose
    sampled actions are stored and given to the critics. SAC explores by
    sampling its policy (no exploration noise).

    The entropy term (H in the losses, what -log pi(a|s) is in the paper):
    for Box, -log pi(a|s) of the sampled action; for the discrete spaces, the
    exact entropy of the categorical (Bernoulli) distributions, which is the
    entropy of the executed action (argmax of the relaxed sample) at any
    temperature, without the sampling noise and the temperature bias of the
    relaxed sample's log probability (option B4 of reports/discrete_sac.md). Supports feedforward and
    recurrent (GRU/LSTM) networks; recurrent batches come from RecReplayBuffer.
    """

    def __init__(
        self,
        spec,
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
            Target entropy of auto_alpha, by default None: -action_dim for Box,
            target_entropy_factor times the maximum entropy for the discrete
            spaces (see default_target_entropy)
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
            act_and_evaluate (an action sampled with the reparameterization
            trick, its log probability and, for the discrete spaces, the exact
            entropy of the policy).
        actor_kwargs, optional
            Keyword arguments of the actor class. For SoftActor: actor_width,
            rec, rec_type, rec_first, d2rl, activation_func, actor_extractor,
            cnn and normalize_images (see SoftActor), by default None (its
            defaults)
        critic, optional
            Critic class, built as critic(observation_space, action_space,
            **critic_kwargs), by default None (QCritic)
        critic_kwargs, optional
            Keyword arguments of the critic class. For QCritic: as for
            SoftActor, with critic_width and critic_extractor, by default None
            (its defaults)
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
        self.alpha_lr = alpha_lr
        self.tau = tau
        self.delay = delay
        self.policy_update_freq = policy_update_freq
        self.counter = 0
        # Last actor loss, reported on updates that skip the actor:
        self.last_actor_loss = 0
        self.last_policy_error = 0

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
        # actions), -log pi(a|s) of the sample for Box:
        self.exact_entropy = get_space_type(self.action_space) != "Box"
        # ########################################################## #

        # ########################################################## #
        #                        Build Models                        #
        # ########################################################## #

        # Networks: the default classes or the user's, built as
        # cls(observation_space, action_space, **kwargs):
        self.actor_class = SoftActor if actor is None else actor
        self.critic_class = QCritic if critic is None else critic
        self.actor_kwargs = dict(actor_kwargs or {})
        self.critic_kwargs = dict(critic_kwargs or {})
        spaces = (self.observation_space, self.action_space)
        self.actor = self.actor_class(*spaces, **self.actor_kwargs).to(DEVICE)
        # SAC has two critics and their targets (no target actor):
        self.critic_1 = self.critic_class(*spaces, **self.critic_kwargs).to(DEVICE)
        self.critic_2 = self.critic_class(*spaces, **self.critic_kwargs).to(DEVICE)
        self.critic_target_1 = self.critic_class(*spaces, **self.critic_kwargs).to(
            DEVICE
        )
        self.critic_target_2 = self.critic_class(*spaces, **self.critic_kwargs).to(
            DEVICE
        )
        # estimate_value and reset use the first critic:
        self.critic = self.critic_1
        # Recurrent networks return an initial hidden state; with either one,
        # the data comes in sequences [batch, seq_len, ...]:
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

    def estimate_value(self, state, action, hidden=None):
        """
        Q-value (first critic) of a state and action (single env or
        [num_envs, dim]), and the new critic hidden state.
        """
        if self.rec_critic and hidden is None:
            raise ValueError("The critic is recurrent: pass its hidden state")
        with torch.no_grad():
            state = self._obs_to_batch(state)
            action = to_batch(action, self.num_actions, self.rec, DEVICE)
            value, new_hidden = self.critic(state, action, hidden=hidden)
            value = value.squeeze().to("cpu").numpy()
        return value, new_hidden

    def update(self, batch, **kwargs):
        """
        A critic step on a batch from the replay buffer and, every `delay`
        calls, actor and alpha steps and a soft update of the target critics.
        Batches are [batch, (seq_len,) dim] with traj_masks marking real steps.
        """
        self.counter += 1
        actor_loss = self.last_actor_loss
        policy_error = self.last_policy_error

        # Initial hidden states from the buffer (None for feedforward networks):
        h_actor = batch.h_actor
        h_critic = batch.h_critic

        # Train networks:
        critic_loss, td_error = self.train_critic(batch, h_actor, h_critic)
        if self.counter % self.delay == 0:
            for _ in range(self.policy_update_freq):
                actor_loss, policy_error = self.train_actor(batch, h_actor, h_critic)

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

    def train_critic(self, batch, h_actor=None, h_critic=None):
        """
        Critic step for both critics on the soft TD target
        r + gamma * (1 - terminal) * (min(Q1', Q2')(s', a') + alpha * H(s', a'))
        with a' ~ pi(s') (the current actor) and H the entropy term (see the
        class docstring), weighted by the PER weights.
        Returns the loss and the TD errors.
        """
        gammas = self._get_gammas(batch)
        weights = self._get_weights(batch)

        # ####################### Get target ####################### #
        with torch.no_grad():
            # Hidden states for the next_observations sequence:
            next_h_actor, next_h_critic_1, next_h_critic_2 = (
                self._get_next_hidden(batch, h_actor, h_critic)
                if self.rec
                else [None, None, None]
            )
            # Next actions sampled from the current policy:
            next_actions, next_log_probs, next_entropy, _ = self.actor.act_and_evaluate(
                batch.next_observations, hidden=next_h_actor, explore=True
            )
            next_entropy = self._entropy_term(next_log_probs, next_entropy)
            # Minimum of the two target critics:
            next_q_1, _ = self.critic_target_1(
                batch.next_observations, next_actions, hidden=next_h_critic_1
            )
            next_q_2, _ = self.critic_target_2(
                batch.next_observations, next_actions, hidden=next_h_critic_2
            )
            next_q = torch.minimum(next_q_1, next_q_2)
            # No bootstrap after a terminal (truncations still bootstrap):
            q_target = batch.rewards + gammas * (1 - batch.terminals) * (
                next_q + self.alpha * next_entropy
            )
        # ########################################################## #

        # ###################### Compute loss ###################### #
        q_values_1, _ = self.critic_1(
            batch.observations, batch.actions, hidden=h_critic
        )
        q_values_2, _ = self.critic_2(
            batch.observations, batch.actions, hidden=h_critic
        )

        # Mean over the real (unpadded) steps; TD error reported for PER:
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

    def train_actor(self, batch, h_actor=None, h_critic=None):
        """
        Actor step minimizing -alpha * H(s, a) - min(Q1, Q2)(s, a) with
        a ~ pi(s) (reparameterized) and H the entropy term (see the class
        docstring), weighted by the PER weights, then an alpha step with the
        same entropy terms when auto_alpha. Returns the loss and the Q-values
        of the policy actions.
        """
        # Freeze the critics, so no gradients are computed for them here:
        self.critic_1.requires_grad_(False)
        self.critic_2.requires_grad_(False)
        weights = self._get_weights(batch)
        traj_masks = batch.traj_masks

        # ################### Compute actor loss ################### #
        actions, log_probs, entropy, _ = self.actor.act_and_evaluate(
            batch.observations,
            hidden=h_actor,
            action_mask=self._mask(batch.action_masks),
            explore=True,
        )
        entropy = self._entropy_term(log_probs, entropy)
        # Minimum Q-value of the two critics for the policy actions:
        q_values_1, _ = self.critic_1(batch.observations, actions, hidden=h_critic)
        q_values_2, _ = self.critic_2(batch.observations, actions, hidden=h_critic)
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

    def _entropy_term(self, log_probs, entropy):
        """
        The entropy term of the losses: the exact entropy for the discrete
        spaces, -log pi(a|s) of the sampled action for Box.
        """
        return entropy if self.exact_entropy else -log_probs

    def _get_next_hidden(self, batch, h_actor, h_critic):
        """
        Hidden states for the next_observations sequence: one step of the
        actor and the target critics on the first observation, from the
        initial hidden states.
        """
        first_obs = batch.observations[:, :1]
        first_actions = batch.actions[:, :1]
        _, next_h_actor = self.actor.act(first_obs, hidden=h_actor)
        _, next_h_critic_1 = self.critic_target_1(
            first_obs, first_actions, hidden=h_critic
        )
        _, next_h_critic_2 = self.critic_target_2(
            first_obs, first_actions, hidden=h_critic
        )
        return next_h_actor, next_h_critic_1, next_h_critic_2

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
