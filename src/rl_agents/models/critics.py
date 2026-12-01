import torch
import torch.nn as nn

from rl_agents.common.utils import get_action_dim, get_obs_shape
from rl_agents.models.base import BaseMLPNet, BaseRecNet, encode, make_encoder

# %%%%%%%%%%%%%%%%%%%%  FILE HEADER  %%%%%%%%%%%%%%%%%%%%%%%%%%%%
# This file includes the default critics, each an encoder and a torso (see
# models/base.py) followed by a linear value layer:
# 1. Value function critic (V-func) - ValueCritic (PPO, A2C)
# 2. Action value function critic (Q-func) - QCritic (DDPG, TD3, SAC)
# They are built from the spaces and keyword arguments, as any critic class
# passed to an agent (critic=..., critic_kwargs=...).
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


class ValueCritic(nn.Module):
    """
    State-value function estimator V(s), e.g. V(s) = 29.12:

        observation -> encoder -> torso -> value layer -> value

    The encoder comes from make_encoder (critic_extractor, cnn and
    normalize_images, see it), the torso has critic_width units (BaseRecNet if
    rec, else BaseMLPNet; rec_type, rec_first, d2rl and activation_func
    configure it). action_space is not used (all critics take the same
    arguments).
    """

    def __init__(
        self,
        observation_space,
        action_space,
        critic_width=64,
        rec=False,
        rec_type="gru",
        rec_first=False,
        d2rl=False,
        activation_func="relu",
        critic_extractor=None,
        cnn=None,
        normalize_images=None,
    ):
        super().__init__()
        self.obs_shape = get_obs_shape(observation_space)
        self.encoder = make_encoder(
            observation_space, critic_extractor, cnn, normalize_images
        )
        # The recurrent torso (rec) or the MLP, which ignores rec_type and
        # rec_first:
        torso_class = BaseRecNet if rec else BaseMLPNet
        self.torso = torso_class(
            self.encoder.output_size,
            critic_width,
            d2rl=d2rl,
            rec_type=rec_type,
            rec_first=rec_first,
            activation_func=activation_func,
        )
        self.value_layer = nn.Linear(self.torso.output_size, 1)

    def init_state(self, batch_size=1):
        """Initial hidden state (None for feedforward torsos)."""
        return self.torso.init_state(batch_size)

    def forward(self, state, hidden=None):
        """Value of the state and the new hidden state."""
        x = encode(self.encoder, state, self.obs_shape)
        features, new_hidden = self.torso(x, hidden=hidden)
        return self.value_layer(features), new_hidden


class QCritic(nn.Module):
    """
    Action-value function estimator Q(s, a), e.g. Q(s, a) = 30.12:

        observation -> encoder -> (+ action) -> torso -> value layer -> value

    with the arguments of ValueCritic. The action (in the agents' format, see
    get_action_dim) joins the encoded observation before the torso.
    """

    def __init__(
        self,
        observation_space,
        action_space,
        critic_width=64,
        rec=False,
        rec_type="gru",
        rec_first=False,
        d2rl=False,
        activation_func="relu",
        critic_extractor=None,
        cnn=None,
        normalize_images=None,
    ):
        super().__init__()
        self.obs_shape = get_obs_shape(observation_space)
        self.encoder = make_encoder(
            observation_space, critic_extractor, cnn, normalize_images
        )
        input_size = self.encoder.output_size + get_action_dim(action_space)
        # The recurrent torso (rec) or the MLP, which ignores rec_type and
        # rec_first:
        torso_class = BaseRecNet if rec else BaseMLPNet
        self.torso = torso_class(
            input_size,
            critic_width,
            d2rl=d2rl,
            rec_type=rec_type,
            rec_first=rec_first,
            activation_func=activation_func,
        )
        self.value_layer = nn.Linear(self.torso.output_size, 1)

    def init_state(self, batch_size=1):
        """Initial hidden state (None for feedforward torsos)."""
        return self.torso.init_state(batch_size)

    def forward(self, state, action, hidden=None):
        """Q-value of the state and action, and the new hidden state."""
        x = encode(self.encoder, state, self.obs_shape)
        x = torch.cat([x, action], dim=-1)
        features, new_hidden = self.torso(x, hidden=hidden)
        return self.value_layer(features), new_hidden
