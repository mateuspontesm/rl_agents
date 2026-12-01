import torch.nn as nn

from rl_agents.common.utils import get_flat_dim, get_obs_shape, get_space_type
from rl_agents.models.base import BaseMLPNet, BaseRecNet, encode, make_encoder
from rl_agents.models.heads import (
    BernoulliHead,
    DeterministicHead,
    GaussianHead,
    OneHotCategoricalHead,
    RelaxedBernoulliHead,
    RelaxedOneHotCategoricalHead,
    TupleHead,
    make_squashed_head,
)

# ########################### FILE HEADER ########################## #
# Actors: an encoder (observations -> encoded observations), a torso (->
# features) and an action head (features -> actions), see models/base.py and
# models/heads.py:
# 1. Actor - composes a given encoder, torso and head
# 2. StochasticActor - default actor of PPO and A2C
# 3. DeterministicActor - default actor of DDPG and TD3
# 4. SoftActor - default actor of SAC (and MASAC)
# The default actors are built from the spaces and keyword arguments, as any
# actor class passed to an agent (actor=..., actor_kwargs=...).
# Actors take observations [batch, (seq_len,) *obs_shape] and return the
# actions [batch, (seq_len,) action_size] with the new hidden state (None for
# feedforward torsos).
# ################################################################## #


class Actor(nn.Module):
    """
    Actor made of an encoder, a torso and an action head:

        observation -> encoder -> torso -> features -> head -> action

    - obs_shape: the shape of one observation;
    - encoder: maps [N, *obs_shape] to [N, output_size] (FlatEncoder,
      NatureCNN or a custom extractor; see make_encoder);
    - torso: BaseMLPNet or BaseRecNet (without output layer), taking the
      encoder's output_size inputs;
    - head: an action head (models/heads.py) taking the torso's output_size
      features.

    Action masks given to act and get_log_prob_entropy go to the head (the
    discrete heads apply them to their logits; the others ignore them). A
    head with its own transform_action_for_env (e.g. for index actions) is
    also the actor's, and the agents use it to convert the actions for the env.
    """

    def __init__(self, obs_shape, encoder, torso, head):
        super().__init__()
        self.obs_shape = tuple(obs_shape)
        self.encoder = encoder
        self.torso = torso
        self.head = head
        self.action_size = head.action_size
        if hasattr(head, "transform_action_for_env"):
            self.transform_action_for_env = head.transform_action_for_env

    def init_state(self, batch_size=1):
        """Initial hidden state (None for feedforward torsos)."""
        return self.torso.init_state(batch_size)

    def act(self, state, hidden=None, action_mask=None, explore=False):
        """
        Action (sampled if explore, else the most likely or the mean) and the
        new hidden state.
        """
        x = encode(self.encoder, state, self.obs_shape)
        features, new_hidden = self.torso(x, hidden=hidden)
        action = self.head.act(features, action_mask, explore=explore)
        return action, new_hidden

    def act_and_evaluate(self, state, hidden=None, action_mask=None, explore=False):
        """
        Action (as act), its log probability, the entropy (as
        get_log_prob_entropy) and the new hidden state, from one pass.
        """
        x = encode(self.encoder, state, self.obs_shape)
        features, new_hidden = self.torso(x, hidden=hidden)
        action, log_prob, entropy = self.head.act_and_evaluate(
            features, action_mask, explore=explore
        )
        return action, log_prob, entropy, new_hidden

    def logits(self, state, hidden=None):
        """
        Raw output of the head's output layer, before masking and the
        activation (see the head's logits), for the logit regulariser of DDPG
        and TD3 (logit_reg).
        """
        x = encode(self.encoder, state, self.obs_shape)
        features, _ = self.torso(x, hidden=hidden)
        return self.head.logits(features)

    def get_log_prob_entropy(self, state, action, hidden=None, action_mask=None):
        """Log probability of the given actions, the entropy and new hidden state."""
        x = encode(self.encoder, state, self.obs_shape)
        features, new_hidden = self.torso(x, hidden=hidden)
        log_prob, entropy = self.head.evaluate(features, action, action_mask)
        return log_prob, entropy, new_hidden


class StochasticActor(Actor):
    """
    Default actor of PPO and A2C: the encoder from make_encoder (actor_extractor,
    cnn and normalize_images, see it), a torso of actor_width units
    (BaseRecNet if rec, else BaseMLPNet; rec_type, rec_first, d2rl and
    activation_func configure it) and the stochastic head for the action space
    (make_head).
    """

    def __init__(
        self,
        observation_space,
        action_space,
        actor_width=64,
        rec=False,
        rec_type="gru",
        rec_first=False,
        d2rl=False,
        activation_func="relu",
        actor_extractor=None,
        cnn=None,
        normalize_images=None,
    ):
        encoder = make_encoder(
            observation_space, actor_extractor, cnn, normalize_images
        )
        # The recurrent torso (rec) or the MLP, which ignores rec_type and
        # rec_first:
        torso_class = BaseRecNet if rec else BaseMLPNet
        torso = torso_class(
            encoder.output_size,
            actor_width,
            d2rl=d2rl,
            rec_type=rec_type,
            rec_first=rec_first,
            activation_func=activation_func,
        )
        head = self.make_head(action_space, torso.output_size)
        super().__init__(get_obs_shape(observation_space), encoder, torso, head)

    @staticmethod
    def make_head(action_space, features_size):
        """
        One-hot categorical (Discrete, MultiDiscrete), Bernoulli (MultiBinary),
        unbounded Gaussian (Box), and a TupleHead of those for Tuple spaces.
        """
        space_type = get_space_type(action_space)
        if space_type == "Discrete":
            return OneHotCategoricalHead(features_size, [action_space.n])
        if space_type == "MultiDiscrete":
            return OneHotCategoricalHead(features_size, action_space.nvec)
        if space_type == "MultiBinary":
            return BernoulliHead(features_size, get_flat_dim(action_space))
        if space_type == "Box":
            return GaussianHead(features_size, get_flat_dim(action_space))
        if space_type == "Tuple":
            return TupleHead(
                [
                    StochasticActor.make_head(space, features_size)
                    for space in action_space.spaces
                ]
            )
        raise NotImplementedError(
            f"{space_type} action spaces are not supported by StochasticActor."
        )


class DeterministicActor(Actor):
    """
    Default actor of DDPG and TD3: the encoder, torso and arguments of
    StochasticActor, and the deterministic or relaxed head for the action
    space (make_head).
    """

    def __init__(
        self,
        observation_space,
        action_space,
        actor_width=64,
        rec=False,
        rec_type="gru",
        rec_first=False,
        d2rl=False,
        activation_func="relu",
        actor_extractor=None,
        cnn=None,
        normalize_images=None,
    ):
        encoder = make_encoder(
            observation_space, actor_extractor, cnn, normalize_images
        )
        # The recurrent torso (rec) or the MLP, which ignores rec_type and
        # rec_first:
        torso_class = BaseRecNet if rec else BaseMLPNet
        torso = torso_class(
            encoder.output_size,
            actor_width,
            d2rl=d2rl,
            rec_type=rec_type,
            rec_first=rec_first,
            activation_func=activation_func,
        )
        head = self.make_head(action_space, torso.output_size)
        super().__init__(get_obs_shape(observation_space), encoder, torso, head)

    @staticmethod
    def make_head(action_space, features_size):
        """
        Relaxed one-hot categorical (Discrete, MultiDiscrete), relaxed
        Bernoulli (MultiBinary) and tanh scaled to the bounds (Box).
        """
        space_type = get_space_type(action_space)
        if space_type == "Discrete":
            return RelaxedOneHotCategoricalHead(features_size, [action_space.n])
        if space_type == "MultiDiscrete":
            return RelaxedOneHotCategoricalHead(features_size, action_space.nvec)
        if space_type == "MultiBinary":
            return RelaxedBernoulliHead(features_size, get_flat_dim(action_space))
        if space_type == "Box":
            return DeterministicHead(features_size, action_space.low, action_space.high)
        raise NotImplementedError(
            f"{space_type} action spaces are not supported by DeterministicActor "
            "(DDPG, TD3)."
        )


class SoftActor(Actor):
    """
    Default actor of SAC: the encoder, torso and arguments of StochasticActor,
    and a head sampled with the reparameterization trick (make_head), so the
    actor loss reaches the actor through the sampled action.
    """

    def __init__(
        self,
        observation_space,
        action_space,
        actor_width=64,
        rec=False,
        rec_type="gru",
        rec_first=False,
        d2rl=False,
        activation_func="relu",
        actor_extractor=None,
        cnn=None,
        normalize_images=None,
    ):
        encoder = make_encoder(
            observation_space, actor_extractor, cnn, normalize_images
        )
        # The recurrent torso (rec) or the MLP, which ignores rec_type and
        # rec_first:
        torso_class = BaseRecNet if rec else BaseMLPNet
        torso = torso_class(
            encoder.output_size,
            actor_width,
            d2rl=d2rl,
            rec_type=rec_type,
            rec_first=rec_first,
            activation_func=activation_func,
        )
        head = self.make_head(action_space, torso.output_size)
        super().__init__(get_obs_shape(observation_space), encoder, torso, head)

    @staticmethod
    def make_head(action_space, features_size):
        """
        Relaxed one-hot categorical (Discrete, MultiDiscrete), relaxed
        Bernoulli (MultiBinary) and tanh-squashed Gaussian (Box), see
        make_squashed_head.
        """
        return make_squashed_head(action_space, features_size, "SAC")
