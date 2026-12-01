import numpy as np
import torch
import torch.optim as optim

from rl_agents.common.utils import action_to_env, get_obs_shape, to_batch
from rl_agents.models.actors import StochasticActor
from rl_agents.models.critics import ValueCritic

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MAPPO:
    """
    PPO for one group of agents (MAPPO, https://arxiv.org/abs/2103.01955).

    The group's agents share the actor and the critic and are their batch
    dimension: act, estimate_value and reset take and return one entry per
    agent [num_agents, ...]. The critic sees critic_observation_space: the
    global state for a centralized critic (MAPPO), or the agent's own
    observation (IPPO). The update is PPO's (clipped surrogate, n_epochs over
    n_minibatches), with the critic on the batch's critic_observations (see
    MultiAgentBatch). Built for each group by OnPolicyWrapper, or directly.
    """

    def __init__(
        self,
        spec,
        group,
        clip_grads=True,
        clip_grads_value=0.5,
        actor_lr=3e-4,
        critic_lr=3e-4,
        n_epochs=4,
        n_minibatches=4,
        normalize_adv=False,
        clip_value=False,
        clip_coef=0.2,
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
            MultiAgentSpec of the task
        group
            The group of spec this learner is for: the spaces of its agents,
            their number, and what the critic sees
            (spec.critic_observation_space: the global state for a centralized
            critic, else the agent's own observation, IPPO)
        clip_grads, optional
            Clip gradients for actor and critic updates, by default True
        clip_grads_value, optional
            Value to clip gradients for actor and critic updates, by default 0.5
        actor_lr, optional
            Actor Learning Rate, by default 3e-4
        critic_lr, optional
            Critic Learning Rate, by default 3e-4
        n_epochs, optional
            Number of epochs for update, by default 4
        n_minibatches, optional
            Number of minibatches, by default 4
        normalize_adv, optional
            Normalize the advantages of each minibatch, by default False
        clip_value, optional
            Clip the value function update around the old values, by default False
        clip_coef, optional
            Clip coefficient for the policy ratio (and the values when
            clip_value), by default 0.2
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
            Keyword arguments of the actor class (see StochasticActor), by
            default None (its defaults)
        critic, optional
            Critic class, built as critic(critic_observation_space,
            action_space, **critic_kwargs), by default None (ValueCritic)
        critic_kwargs, optional
            Keyword arguments of the critic class (see ValueCritic), by
            default None (its defaults)
        """
        # Save parameters:
        self.entropy_coef = entropy_coef
        self.clip_grads = clip_grads
        self.clip_grads_value = clip_grads_value
        self.clip_value = clip_value
        self.clip_coef = clip_coef
        self.n_epochs = n_epochs
        self.n_minibatches = n_minibatches
        self.normalize_adv = normalize_adv
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.masking = masking

        # Spaces of one agent of the group, and what the critic sees:
        self.spec = spec
        self.group = group
        members = spec.groups[group]
        self.observation_space = spec.observation_spaces[members[0]]
        self.action_space = spec.action_spaces[members[0]]
        self.critic_observation_space = spec.critic_observation_space(group)
        self.num_agents = len(members)
        self.obs_shape = get_obs_shape(self.observation_space)
        self.critic_obs_shape = get_obs_shape(self.critic_observation_space)

        # Networks: the default classes or the user's, built as
        # cls(observation_space, action_space, **kwargs), the critic on what
        # it sees:
        self.actor_class = StochasticActor if actor is None else actor
        self.critic_class = ValueCritic if critic is None else critic
        self.actor_kwargs = dict(actor_kwargs or {})
        self.critic_kwargs = dict(critic_kwargs or {})
        self.actor = self.actor_class(
            self.observation_space, self.action_space, **self.actor_kwargs
        ).to(DEVICE)
        self.critic = self.critic_class(
            self.critic_observation_space, self.action_space, **self.critic_kwargs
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

    def reset(self):
        """
        Initial hidden states (h_actor, h_critic) of the group's agents (None
        for feedforward networks).
        """
        h_actor = self.actor.init_state(self.num_agents)
        h_critic = self.critic.init_state(self.num_agents)
        return h_actor, h_critic

    def act(self, observations, hidden=None, action_mask=None, explore=True):
        """
        Actions [num_agents, action_dim] (in the agents' format, see
        action_to_env) for the group's observations [num_agents, *obs_shape],
        and the new actor hidden state.
        """
        if self.rec_actor and hidden is None:
            raise ValueError("The actor is recurrent: pass its hidden state")

        with torch.no_grad():
            observations = to_batch(observations, self.obs_shape, self.rec, DEVICE)
            if action_mask is not None:
                action_mask = to_batch(
                    action_mask, np.shape(action_mask)[-1], self.rec, DEVICE
                )
            action, new_hidden = self.actor.act(
                observations,
                hidden=hidden,
                action_mask=self._mask(action_mask),
                explore=explore,
            )
        return action.reshape(self.num_agents, -1).cpu().numpy(), new_hidden

    def estimate_value(self, critic_observations, hidden=None):
        """
        Values [num_agents] of what the critic sees, [num_agents,
        *critic_obs_shape], and the new critic hidden state.
        """
        if self.rec_critic and hidden is None:
            raise ValueError("The critic is recurrent: pass its hidden state")

        with torch.no_grad():
            critic_observations = to_batch(
                critic_observations, self.critic_obs_shape, self.rec, DEVICE
            )
            value, new_hidden = self.critic(critic_observations, hidden=hidden)
        return value.reshape(self.num_agents).cpu().numpy(), new_hidden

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

    def _mask(self, action_mask):
        """The action masks for the actor (None without masking)."""
        return action_mask if self.masking else None

    def _critic_observations(self, batch):
        """What the critic sees: the batch's critic_observations, or observations."""
        if getattr(batch, "critic_observations", None) is None:
            return batch.observations
        return batch.critic_observations

    def _get_mb_hidden(self, hidden, mb_idxs):
        """
        Minibatch slice of an initial hidden state [n_layers, batch, hidden]
        (e.g. GRU) or a tuple of them (e.g. LSTM (hx, cx)). None stays None.
        """
        h_slice = np.s_[:, mb_idxs, :]
        if hidden is None:
            mb_hidden = None
        elif isinstance(hidden, (list, tuple)):
            mb_hidden = tuple(h[h_slice] for h in hidden)
        else:
            mb_hidden = hidden[h_slice]
        return mb_hidden

    def update(self, batch):
        """
        PPO update on a batch from the on-policy buffer: n_epochs passes over
        shuffled minibatches, updating the critic and then the actor on each.
        Batches are [batch, (seq_len,) dim] with traj_masks marking real steps.
        """
        batch_size = batch.rewards.shape[0]
        minibatch_size = batch_size // self.n_minibatches

        # What the critic sees (the global state for a centralized critic):
        critic_observations = self._critic_observations(batch)

        # Initial hidden states from the buffer (None for feedforward networks):
        h_actor = batch.h_actor
        h_critic = batch.h_critic

        # Log probs and entropy of the policy that generated the samples:
        with torch.no_grad():
            old_log_probs, old_entropy, _ = self.actor.get_log_prob_entropy(
                batch.observations,
                batch.actions,
                hidden=h_actor,
                action_mask=self._mask(batch.action_masks),
            )
            # Zero the padded steps:
            if self.rec:
                old_log_probs[batch.traj_masks == 0] = 0.0
                old_entropy[batch.traj_masks == 0] = 0.0

        # Training loop:
        for epoch in range(self.n_epochs):
            idxs = torch.randperm(batch_size)
            for start in range(0, batch_size, minibatch_size):
                # Minibatch indexes (the last one may be smaller):
                end = start + minibatch_size
                mb_idxs = idxs[start:end]
                true_minibatch_size = len(mb_idxs)

                # Minibatch slice and hidden states:
                if self.rec:
                    mb_slice = np.s_[mb_idxs, :, :]
                    mb_h_actor = self._get_mb_hidden(h_actor, mb_idxs)
                    mb_h_critic = self._get_mb_hidden(h_critic, mb_idxs)
                else:
                    mb_slice = np.s_[mb_idxs]
                    mb_h_actor = None
                    mb_h_critic = None
                mb_traj_masks = batch.traj_masks[mb_slice]

                # Values, log probs and entropy under the current networks:
                new_values, _ = self.critic(
                    critic_observations[mb_slice], hidden=mb_h_critic
                )
                new_log_probs, new_entropy, _ = self.actor.get_log_prob_entropy(
                    batch.observations[mb_slice],
                    batch.actions[mb_slice],
                    action_mask=self._mask(batch.action_masks[mb_slice]),
                    hidden=mb_h_actor,
                )
                # Zero the padded steps:
                if self.rec:
                    new_log_probs[mb_traj_masks == 0] = 0.0
                    new_entropy[mb_traj_masks == 0] = 0.0

                # Importance sampling ratio between the current and old policy:
                log_ratio = new_log_probs - old_log_probs[mb_slice]
                ratio = log_ratio.exp()
                assert not torch.isinf(ratio).any(), "Inf detected in ratio"
                assert not torch.isnan(ratio).any(), "NaN detected in ratio"

                # Approximate KL divergence (not used in the update yet):
                with torch.no_grad():
                    approx_kl = self._calculate_approx_kl(
                        ratio, log_ratio, mb_traj_masks
                    )

                # ##################### Critic loss #################### #
                mb_returns = batch.returns[mb_slice]
                mb_values = batch.values[mb_slice]
                assert (
                    new_values.shape == mb_returns.shape
                ), f"Incompatible shapes in critic loss, got {new_values.shape} and {mb_returns.shape}"

                critic_error = (new_values - mb_returns) * mb_traj_masks
                v_loss = critic_error.pow(2)

                # Clipped value loss (off by default):
                if self.clip_value:
                    v_clipped = mb_values + torch.clamp(
                        new_values - mb_values,
                        -self.clip_coef,
                        self.clip_coef,
                    )
                    v_clipped = v_clipped * mb_traj_masks
                    v_loss_clipped = (v_clipped - mb_returns) ** 2
                    v_loss_max = torch.max(v_loss, v_loss_clipped)
                    # Mean over the real (unpadded) steps:
                    critic_loss = 0.5 * (v_loss_max.sum() / mb_traj_masks.sum())
                else:
                    critic_loss = 0.5 * (v_loss.sum() / mb_traj_masks.sum())

                # Update critic:
                self.critic_optim.zero_grad()
                critic_loss.backward()
                if self.clip_grads:
                    torch.nn.utils.clip_grad_norm_(
                        self.critic.parameters(), self.clip_grads_value
                    )
                self.critic_optim.step()

                # ##################### Actor loss ##################### #
                mb_advantages = batch.advantages[mb_slice]
                if self.normalize_adv:
                    adv_mean = mb_advantages[mb_traj_masks != 0].flatten().mean()
                    adv_std = mb_advantages[mb_traj_masks != 0].flatten().std()
                    mb_advantages = (mb_advantages - adv_mean) / (adv_std + 1e-8)

                # Clipped surrogate (policy gradient) loss and entropy bonus:
                assert (
                    ratio.shape == mb_advantages.shape
                ), f"Incompatible shapes in policy loss. Got {ratio.shape} and {mb_advantages.shape}"

                pg_loss_1 = -mb_advantages * ratio * mb_traj_masks
                pg_loss_2 = (
                    -mb_advantages
                    * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                    * mb_traj_masks
                )
                pg_loss = torch.max(pg_loss_1, pg_loss_2).sum() / mb_traj_masks.sum()
                entropy_loss = new_entropy.nansum() / mb_traj_masks.sum()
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

    @staticmethod
    def _calculate_approx_kl(ratio, logratio, masks):
        """
        Approximate KL divergence between the old and current policy, averaged
        over the real steps (http://joschu.net/blog/kl-approx.html).
        """
        old_approx_kl = (-logratio).sum() / masks.sum()
        approx_kl = ((ratio - 1) - logratio).sum() / masks.sum()
        return approx_kl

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
