import numpy as np
import torch
import torch.optim as optim

from rl_agents.common.utils import action_to_env, get_obs_shape, to_batch
from rl_agents.models.actors import StochasticActor
from rl_agents.models.critics import ValueCritic

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MAA2C:
    """
    A2C for one group of agents (MAA2C).

    The group's agents share the actor and the critic and are their batch
    dimension: act, estimate_value and reset take and return one entry per
    agent [num_agents, ...]. The critic sees critic_observation_space: the
    global state for a centralized critic (MAA2C), or the agent's own
    observation (IA2C). The update is A2C's (one full-batch step), with the
    critic on the batch's critic_observations (see MultiAgentBatch). Built for
    each group by OnPolicyWrapper, or directly.
    """

    def __init__(
        self,
        spec,
        group,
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
            MultiAgentSpec of the task
        group
            The group of spec this learner is for: the spaces of its agents,
            their number, and what the critic sees
            (spec.critic_observation_space: the global state for a centralized
            critic, else the agent's own observation, IA2C)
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

    def update(self, batch):
        """
        A2C update on a batch from the on-policy buffer: one critic step on the
        returns and one actor step on the advantages. Batches are
        [batch, (seq_len,) dim] with traj_masks marking real steps.
        """
        # What the critic sees (the global state for a centralized critic):
        critic_observations = self._critic_observations(batch)

        # Initial hidden states from the buffer (None for feedforward networks):
        h_actor = batch.h_actor
        h_critic = batch.h_critic
        traj_masks = batch.traj_masks

        # ####################### Critic loss ###################### #
        values, _ = self.critic(critic_observations, hidden=h_critic)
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
