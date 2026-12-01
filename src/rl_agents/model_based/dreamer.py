from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Independent, Normal, kl_divergence

from rl_agents.common.utils import (
    action_to_env,
    format_obs,
    get_action_dim,
    get_flat_dim,
    get_space_type,
    to_numpy_action,
)
from rl_agents.models.actors import Actor
from rl_agents.models.base import BaseMLPNet, FlatEncoder
from rl_agents.models.heads import (
    BernoulliHead,
    GaussianHead,
    OneHotCategoricalHead,
    RelaxedBernoulliHead,
    RelaxedOneHotCategoricalHead,
    SquashedGaussianHead,
    StraightThroughOneHotHead,
    TruncatedGaussianHead,
)
from rl_agents.models.world_models import RSSM, ObservationEncoder, make_decoder

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DISCRETE_GRADS = ("relaxed", "st", "reinforce")
CONTINUOUS_DISTS = ("tanh_normal", "normal", "trunc_normal")


def _elu_mlp(input_size, hidden_size, output_size, n_layers=2):
    """BaseMLPNet with ELU (Dreamer's MLPs, as the notebook's)."""
    return BaseMLPNet(
        input_size, hidden_size, output_size, n_layers=n_layers, activation_func=F.elu
    )


def make_dreamer_head(action_space, features_size, discrete_grad, continuous_dist, temperature, min_std):
    """
    The actor's head for the action space:
    - Discrete / MultiDiscrete: relaxed one-hot (discrete_grad "relaxed",
      the default, as DDPG/TD3/SAC), straight-through one-hot ("st") or
      one-hot categorical ("reinforce");
    - MultiBinary: relaxed Bernoulli ("relaxed") or Bernoulli ("reinforce");
    - Box: a Gaussian with a state-dependent std (min_std): tanh-squashed
      ("tanh_normal", the default), unbounded ("normal") or truncated to the
      bounds ("trunc_normal").
    """
    space_type = get_space_type(action_space)
    if space_type in ("Discrete", "MultiDiscrete"):
        nvec = [action_space.n] if space_type == "Discrete" else action_space.nvec
        if discrete_grad == "relaxed":
            return RelaxedOneHotCategoricalHead(features_size, nvec, temperature)
        if discrete_grad == "st":
            return StraightThroughOneHotHead(features_size, nvec)
        return OneHotCategoricalHead(features_size, nvec)
    if space_type == "MultiBinary":
        n = get_flat_dim(action_space)
        if discrete_grad == "relaxed":
            return RelaxedBernoulliHead(features_size, n, temperature)
        if discrete_grad == "reinforce":
            return BernoulliHead(features_size, n)
        raise ValueError(
            'MultiBinary actions take discrete_grad "relaxed" or "reinforce" (there '
            "is no straight-through Bernoulli head)."
        )
    if space_type == "Box":
        low, high = action_space.low, action_space.high
        if continuous_dist == "tanh_normal":
            return SquashedGaussianHead(
                features_size, low, high, state_dependent_std=True, min_std=min_std
            )
        if continuous_dist == "normal":
            return GaussianHead(
                features_size, get_flat_dim(action_space), state_dependent_std=True, min_std=min_std
            )
        return TruncatedGaussianHead(
            features_size, low, high, state_dependent_std=True, min_std=min_std
        )
    raise NotImplementedError(f"{space_type} action spaces are not supported by Dreamer.")


class Dreamer:
    """
    Dreamer (https://arxiv.org/abs/1912.01603, with DreamerV2's continue
    model, https://arxiv.org/abs/2010.02193), ported from the user's
    dreamer_from_zero_v2 notebook. The world model (ObservationEncoder, RSSM,
    decoder, reward and continue models, models/world_models.py) is learned
    from chunks of a SequenceReplayBuffer (learn_dynamics); the actor and the
    critic learn on trajectories imagined in the model from every posterior
    latent (behavior_learning):

        agent = Dreamer(spec)
        buffer = SequenceReplayBuffer(spec)
        hidden = agent.reset()
        buffer.add(obs, is_first=True)
        action, hidden = agent.act(obs, hidden)
        next_obs, reward, terminal, truncated, _ = env.step(
            agent.transform_action_for_env(action)
        )
        buffer.add(next_obs, action, reward, is_terminal=terminal)
        ...
        info = agent.update(buffer.sample(batch_size, batch_length))

    - The latent is (h, z): a deterministic GRU state and a Gaussian
      stochastic state; act carries the hidden state (h, z, previous action),
      reset gives the initial one.
    - learn_dynamics: posterior latents over each chunk (resetting the latent
      where is_first), the reconstruction of the observations (obs / 255 -
      0.5 for images under the default CNN), the reward of a_{t-1} (not at
      is_first), the KL between posterior and prior (free nats), and the
      continue flag gamma * (1 - terminal).
    - behavior_learning: horizon steps imagined with the actor from every
      posterior latent (keeping s_0), lambda-returns, the imagined steps
      weighted by the predicted probability of reaching them; the actor
      maximizes the returns by backpropagating through the imagined dynamics
      (Box, and the discrete actions with discrete_grad "relaxed" or "st"),
      or with REINFORCE on the advantages ("reinforce"), plus actor_entropy
      times the policy's entropy; the critic regresses v(s_k) on the
      lambda-return of s_k. return_norm divides the actor objective by
      max(1, S), S an EMA of the returns' 5-95 percentile range (DreamerV3).

    Single env (no vector envs); feedforward networks; observations flat,
    images under the default CNN, or an extractor with its decoder.
    """

    def __init__(
        self,
        spec,
        stoch_size=30,
        deter_size=200,
        hidden_size=200,
        embed_size=256,
        min_std=0.1,
        actor_width=300,
        critic_width=300,
        discrete_grad="relaxed",
        continuous_dist="tanh_normal",
        temperature=1.0,
        actor_min_std=0.1,
        actor_entropy=None,
        extractor=None,
        decoder=None,
        cnn=None,
        normalize_images=None,
        model_lr=6e-4,
        actor_lr=8e-5,
        critic_lr=8e-5,
        clip_grads_value=100.0,
        use_continue=True,
        gamma=0.99,
        gae_lmb=0.95,
        kl_free_nats=3.0,
        kl_loss_scale=1.0,
        continue_scale=1.0,
        horizon=15,
        return_norm=False,
        **kwargs,
    ):
        """
        Parameters
        ----------
        spec
            EnvSpec of a single env
        stoch_size, deter_size, hidden_size, embed_size, min_std, optional
            The RSSM's stochastic and deterministic sizes, the hidden size of
            the world model's MLPs, the embedding size of flat observations
            and the minimum std of z, by default 30, 200, 200, 256, 0.1
        actor_width, critic_width, optional
            Units of the actor's and critic's hidden layers (two, ELU), by
            default 300
        discrete_grad, optional
            The actor's gradient for discrete actions: "relaxed" (default,
            Gumbel-Softmax samples backpropagated through the dynamics, as
            DDPG/TD3/SAC use relaxed actions), "st" (straight-through one-hot
            samples) or "reinforce" (hard samples, REINFORCE)
        continuous_dist, optional
            The actor's distribution for Box actions: "tanh_normal"
            (default), "normal" or "trunc_normal" (state-dependent std)
        temperature, optional
            Gumbel-Softmax temperature of the relaxed heads, by default 1
        actor_min_std, optional
            Minimum std of the Box actor, by default 0.1
        actor_entropy, optional
            Weight of the entropy bonus, by default None: 1e-3 for discrete
            actions, 0 for Box
        extractor, decoder, cnn, normalize_images, optional
            The observation encoder (see make_encoder) and, with an
            extractor, its decoder factory decoder(observation_space,
            latent_size)
        model_lr, actor_lr, critic_lr, optional
            Adam learning rates, by default 6e-4, 8e-5, 8e-5
        clip_grads_value, optional
            Gradient norm clip of each optimizer, by default 100
        use_continue, optional
            Learn the continue flag (envs that terminate), by default True;
            else gamma everywhere
        gamma, gae_lmb, horizon, optional
            Discount, lambda of the returns and imagination horizon, by
            default 0.99, 0.95, 15
        kl_free_nats, kl_loss_scale, continue_scale, optional
            World-model loss terms, by default 3, 1, 1
        return_norm, optional
            DreamerV3's return normalization of the actor objective, by
            default False
        """
        if spec.num_envs is not None:
            raise ValueError("Dreamer takes a single env (spec.num_envs is None) for now.")
        if discrete_grad not in DISCRETE_GRADS:
            raise ValueError(f"discrete_grad must be one of {DISCRETE_GRADS}, not {discrete_grad!r}.")
        if continuous_dist not in CONTINUOUS_DISTS:
            raise ValueError(
                f"continuous_dist must be one of {CONTINUOUS_DISTS}, not {continuous_dist!r}."
            )
        self.spec = spec
        self.observation_space = spec.observation_space
        self.action_space = spec.action_space
        self.action_size = get_action_dim(self.action_space)
        self.discrete = get_space_type(self.action_space) != "Box"
        self.reinforce = self.discrete and discrete_grad == "reinforce"
        self.stoch_size = stoch_size
        self.deter_size = deter_size
        self.latent_size = stoch_size + deter_size
        self.device = DEVICE
        self.clip_grads_value = clip_grads_value
        self.use_continue = use_continue
        self.gamma = gamma
        self.gae_lmb = gae_lmb
        self.kl_free_nats = kl_free_nats
        self.kl_loss_scale = kl_loss_scale
        self.continue_scale = continue_scale
        self.horizon = horizon
        self.return_norm = return_norm
        self.return_scale = None  # EMA of the returns' 5-95 percentile range
        if actor_entropy is None:
            actor_entropy = 1e-3 if self.discrete else 0.0
        self.actor_entropy = actor_entropy

        # ######################## World model ######################## #
        self.encoder = ObservationEncoder(
            self.observation_space, extractor, cnn, normalize_images, hidden_size, embed_size
        ).to(DEVICE)
        self.rssm = RSSM(
            self.action_size, self.encoder.output_size, stoch_size, deter_size, hidden_size, min_std
        ).to(DEVICE)
        self.decoder = make_decoder(
            self.observation_space, self.encoder, self.latent_size, hidden_size, decoder
        ).to(DEVICE)
        # Images normalized by the default CNN are reconstructed as obs / 255 - 0.5:
        self.image_target = (
            self.encoder.is_default_cnn and self.encoder.encoder.normalize_images
        )
        self.reward_model = _elu_mlp(self.latent_size, hidden_size, 1).to(DEVICE)
        self.continue_model = (
            _elu_mlp(self.latent_size, hidden_size, 1).to(DEVICE) if use_continue else None
        )

        # ####################### Actor-critic ######################## #
        # The actor is a library Actor on the latent [h, z]:
        head = make_dreamer_head(
            self.action_space, actor_width, discrete_grad, continuous_dist, temperature, actor_min_std
        )
        self.actor = Actor(
            (self.latent_size,),
            FlatEncoder((self.latent_size,)),
            _elu_mlp(self.latent_size, actor_width, None),
            head,
        ).to(DEVICE)
        self.critic = _elu_mlp(self.latent_size, critic_width, 1).to(DEVICE)

        # ######################## Optimizers ######################### #
        self.model_optimizer = torch.optim.Adam(self.world_parameters(), lr=model_lr)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

    def world_parameters(self):
        """The parameters of the world model's parts."""
        parts = [self.encoder, self.rssm, self.decoder, self.reward_model]
        if self.continue_model is not None:
            parts.append(self.continue_model)
        return list(chain(*(p.parameters() for p in parts)))

    # ------------------------- Acting -------------------------- #

    def reset(self, batch_size=1):
        """Initial hidden state: (h, z, previous action), zeros."""
        deter, stoch = self.rssm.initial_state(batch_size, DEVICE)
        return deter, stoch, torch.zeros(batch_size, self.action_size, device=DEVICE)

    @torch.no_grad()
    def act(self, observation, hidden, explore=True):
        """
        Action [action_dim] (numpy, the agents' format) for one observation,
        and the new hidden state (h, z, this action): h from the previous
        (h, z, action), z from the posterior. explore samples the actor (else
        its greedy action: the argmax or the probabilities for discrete
        actions, the mode for Box).
        """
        deter, stoch, prev_action = hidden
        obs = torch.as_tensor(
            format_obs(observation, self.observation_space), dtype=torch.float32, device=DEVICE
        )
        deter = self.rssm.recurrent(deter, stoch, prev_action)
        _, stoch = self.rssm.posterior(deter, self.encoder(obs))
        action, _ = self.actor.act(torch.cat([deter, stoch], -1), explore=explore)
        return to_numpy_action(action, False), (deter, stoch, action)

    def transform_action_for_env(self, action):
        """The action in the env's format (see action_to_env)."""
        return action_to_env(action, self.action_space)

    # ---------------------- World model ------------------------ #

    def observation_target(self, observations):
        """What the decoder reconstructs: obs / 255 - 0.5 for images, else obs."""
        return observations / 255.0 - 0.5 if self.image_target else observations

    def observe(self, observations, actions, is_first):
        """
        Posterior latents over chunks [B, T] (observations [B, T, *obs_shape],
        actions a_{t-1} [B, T, action_size], is_first [B, T, 1], where the
        latent and the previous action restart from zero). Returns h and z
        [B, T, size] and the posterior and prior (Normal [B, T, stoch]).
        """
        batch_size, seq_len = actions.shape[:2]
        embedded = self.encoder(observations)
        deter, stoch = self.rssm.initial_state(batch_size, actions.device)
        deters, stochs, posts, priors = [], [], [], []
        for t in range(seq_len):
            keep = 1.0 - is_first[:, t]
            deter, stoch = deter * keep, stoch * keep
            deter = self.rssm.recurrent(deter, stoch, actions[:, t] * keep)
            prior, _ = self.rssm.prior(deter)
            posterior, stoch = self.rssm.posterior(deter, embedded[:, t])
            deters.append(deter)
            stochs.append(stoch)
            posts.append(posterior)
            priors.append(prior)

        def stacked(dists):
            return Normal(
                torch.stack([d.mean for d in dists], 1),
                torch.stack([d.scale for d in dists], 1),
            )

        return torch.stack(deters, 1), torch.stack(stochs, 1), stacked(posts), stacked(priors)

    def learn_dynamics(self, batch):
        """
        World-model step on a SequenceBatch [B, T]. Returns the posterior
        latents h and z [B, T, size] (detached: the starts of the
        imagination) and the losses.
        """
        observations = batch.observations
        deter, stoch, posterior, prior = self.observe(
            observations, batch.actions, batch.is_first
        )
        latent = torch.cat([deter, stoch], dim=-1)
        obs_dims = len(self.decoder_shape)

        # Reconstruction of every observation:
        recon = self.decoder(latent.reshape(-1, self.latent_size)).reshape(
            *latent.shape[:-1], *self.decoder_shape
        )
        target = self.observation_target(observations)
        recon_loss = -Independent(Normal(recon, 1.0), obs_dims).log_prob(target).mean()

        # Reward of the action that led to obs_t (none at is_first):
        valid = 1.0 - batch.is_first
        reward_mean, _ = self.reward_model(latent)
        reward_ll = Normal(reward_mean, 1.0).log_prob(batch.rewards)
        reward_loss = -(reward_ll * valid).sum() / valid.sum().clamp(min=1)

        # KL between posterior and prior, with free nats:
        kl = kl_divergence(Independent(posterior, 1), Independent(prior, 1)).mean()
        kl_loss = torch.clamp(kl, min=self.kl_free_nats)

        loss = self.kl_loss_scale * kl_loss + reward_loss + recon_loss
        info = {
            "loss_kl": kl_loss.item(),
            "loss_recon": recon_loss.item(),
            "loss_reward": reward_loss.item(),
        }
        if self.continue_model is not None:
            # Continue flag of obs_t, as the discount gamma * (1 - terminal):
            logits, _ = self.continue_model(latent)
            targets = (1.0 - batch.is_terminal) * self.gamma
            continue_ll = Bernoulli(logits=logits, validate_args=False).log_prob(targets)
            continue_loss = -self.continue_scale * continue_ll.mean()
            loss = loss + continue_loss
            info["loss_continue"] = continue_loss.item()

        self.model_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.world_parameters(), self.clip_grads_value)
        self.model_optimizer.step()
        info["loss_model"] = loss.item()
        return deter.detach(), stoch.detach(), info

    @property
    def decoder_shape(self):
        """The shape of a reconstructed observation."""
        return tuple(self.encoder.obs_shape)

    # ------------------------ Behavior ------------------------- #

    def lambda_returns(self, rewards, values, continues):
        """
        G_k = r_{k+1} + c_{k+1} ((1 - lambda) v_{k+1} + lambda G_{k+1}), G_H =
        v_H: the lambda-returns of s_0 .. s_{H-1}, [N, H, 1] (rewards and
        continues of s_1 .. s_H [N, H, 1], values of s_0 .. s_H [N, H + 1, 1]).
        """
        last = values[:, -1]
        returns = []
        for k in reversed(range(rewards.shape[1])):
            last = rewards[:, k] + continues[:, k] * (
                (1 - self.gae_lmb) * values[:, k + 1] + self.gae_lmb * last
            )
            returns.append(last)
        return torch.stack(list(reversed(returns)), dim=1)

    @torch.no_grad()
    def _return_norm(self, returns):
        """max(1, S): S is the EMA of the returns' 95th - 5th percentile range."""
        q = torch.tensor([0.05, 0.95], device=returns.device)
        low, high = torch.quantile(returns.flatten().float(), q)
        scale = float(high - low)
        if self.return_scale is None:
            self.return_scale = scale
        else:
            self.return_scale = 0.99 * self.return_scale + 0.01 * scale
        return max(1.0, self.return_scale)

    def behavior_learning(self, deter, stoch):
        """
        Actor and critic steps on trajectories imagined for horizon steps
        from every posterior latent [B, T, size] of the batch.
        """
        deter = deter.reshape(-1, self.deter_size)
        stoch = stoch.reshape(-1, self.stoch_size)

        # States s_0 .. s_H, actions a_0 .. a_{H-1} (taken at s_0 .. s_{H-1}):
        deters, stochs, log_probs, entropies = [deter], [stoch], [], []
        for _ in range(self.horizon):
            action, log_prob, entropy, _ = self.actor.act_and_evaluate(
                torch.cat([deter, stoch], -1), explore=True
            )
            deter = self.rssm.recurrent(deter, stoch, action)
            _, stoch = self.rssm.prior(deter)
            deters.append(deter)
            stochs.append(stoch)
            log_probs.append(log_prob)
            entropies.append(entropy)
        latent = torch.cat([torch.stack(deters, 1), torch.stack(stochs, 1)], -1)

        # Rewards and continues of s_1 .. s_H (the outcome of a_0 .. a_{H-1}),
        # values of s_0 .. s_H:
        rewards, _ = self.reward_model(latent[:, 1:])
        values, _ = self.critic(latent)
        if self.continue_model is not None:
            logits, _ = self.continue_model(latent[:, 1:])
            continues = torch.sigmoid(logits)
        else:
            continues = self.gamma * torch.ones_like(rewards)
        returns = self.lambda_returns(rewards, values, continues)

        # Weights: the predicted probability of reaching s_k (1 without the
        # continue model, as DreamerV1):
        if self.continue_model is not None:
            reach = torch.cat(
                [torch.ones_like(continues[:, :1]), continues[:, :-1] / self.gamma], 1
            )
            weights = torch.cumprod(reach, dim=1).detach()
        else:
            weights = torch.ones_like(returns)

        norm = self._return_norm(returns) if self.return_norm else 1.0

        # ##################### Actor step ###################### #
        if self.reinforce:
            advantages = (returns - values[:, :-1]).detach() / norm
            objective = torch.stack(log_probs, dim=1) * advantages
        else:
            # Backpropagation of the returns through the imagined dynamics:
            objective = returns / norm
        if self.actor_entropy > 0:
            objective = objective + self.actor_entropy * torch.stack(entropies, dim=1)
        actor_loss = -(weights * objective).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.clip_grads_value)
        self.actor_optimizer.step()

        # ##################### Critic step ##################### #
        value_mean, _ = self.critic(latent[:, :-1].detach())
        value_ll = Normal(value_mean, 1.0).log_prob(returns.detach())
        critic_loss = -(weights * value_ll).mean()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.clip_grads_value)
        self.critic_optimizer.step()

        info = {"actor_loss": actor_loss.item(), "critic_loss": critic_loss.item()}
        if self.return_norm:
            info["return_scale"] = float(self.return_scale)
        if self.discrete:
            info["entropy"] = torch.stack(entropies, dim=1).mean().item()
        return info

    def update(self, batch):
        """World-model step, then actor and critic steps, on a SequenceBatch."""
        deter, stoch, model_info = self.learn_dynamics(batch)
        return {**model_info, **self.behavior_learning(deter, stoch)}

    # ------------------------- Saving -------------------------- #

    PARTS = ("encoder", "rssm", "decoder", "reward_model", "continue_model", "actor", "critic")

    def get_model(self):
        """{"state_dict": {part: state_dict}} of every part."""
        return {
            "state_dict": {
                name: getattr(self, name).state_dict()
                for name in self.PARTS
                if getattr(self, name) is not None
            }
        }

    def load_model(self, model):
        """Loads a get_model() dict."""
        for name, state in model["state_dict"].items():
            getattr(self, name).load_state_dict(state)
