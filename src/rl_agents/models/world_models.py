import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from rl_agents.common.utils import get_obs_shape
from rl_agents.models.base import BaseMLPNet, FlatEncoder, NatureCNN, encode, make_encoder

# ########################### FILE HEADER ########################## #
# The parts of Dreamer's world model (ported from the dreamer_from_zero_v2
# notebook); Dreamer builds them and owns their learning (the models have no
# learning functions):
# 1. ObservationEncoder: observations -> embeddings, through make_encoder
#    (flat observations, the default CNN for images, or an extractor).
# 2. MLPDecoder / NatureCNNDecoder / make_decoder: latent [h, z] ->
#    observation (the decoder of a custom extractor is a user factory).
# 3. RSSM: the recurrent state-space model (deterministic h, Gaussian z),
#    its recurrent, prior and posterior steps.
# ################################################################## #


def _mlp(input_size, hidden_size, output_size, n_layers):
    """BaseMLPNet with ELU (the world model's MLPs, as the notebook's)."""
    return BaseMLPNet(
        input_size, hidden_size, output_size, n_layers=n_layers, activation_func=F.elu
    )


class ObservationEncoder(nn.Module):
    """
    Observations [B, (T,) *obs_shape] -> embeddings [B, (T,) output_size],
    with the encoder of make_encoder (as the agents' networks): for flat
    observations, the notebook's MLP after it (Linear(dim, hidden) ELU
    Linear(hidden, embed_size) ELU); for images, the default CNN (NatureCNN,
    /255 inside it) and its features; or a user extractor and its features.
    """

    def __init__(
        self,
        observation_space,
        extractor=None,
        cnn=None,
        normalize_images=None,
        hidden_size=200,
        embed_size=256,
    ):
        super().__init__()
        self.obs_shape = get_obs_shape(observation_space)
        self.encoder = make_encoder(observation_space, extractor, cnn, normalize_images)
        self.is_flat = isinstance(self.encoder, FlatEncoder)
        self.is_default_cnn = isinstance(self.encoder, NatureCNN)
        if self.is_flat:
            self.mlp = nn.Sequential(
                nn.Linear(self.encoder.output_size, hidden_size),
                nn.ELU(),
                nn.Linear(hidden_size, embed_size),
                nn.ELU(),
            )
            self.output_size = embed_size
        else:
            self.mlp = nn.Identity()
            self.output_size = self.encoder.output_size

    def forward(self, observations):
        return self.mlp(encode(self.encoder, observations, self.obs_shape))


class MLPDecoder(nn.Module):
    """Latents [N, latent_size] -> flat observations [N, obs_dim] (the notebook's)."""

    def __init__(self, latent_size, obs_dim, hidden_size=200):
        super().__init__()
        self.net = _mlp(latent_size, hidden_size, obs_dim, n_layers=2)

    def forward(self, latents):
        output, _ = self.net(latents)
        return output


class NatureCNNDecoder(nn.Module):
    """
    Latents [N, latent_size] -> images [N, *image_shape]: the mirror of
    NatureCNN (a linear layer to features_dim, one to the last feature map,
    then transposed convolutions with kernels 3, 4, 8 and strides 1, 2, 4),
    with output paddings that land exactly on the image's height and width
    (any image NatureCNN takes, (C, H, W) or (H, W)). No output activation:
    the images are reconstructed in the agent's preprocessed scale (Dreamer:
    obs / 255 - 0.5).
    """

    def __init__(self, latent_size, image_shape, features_dim=512):
        super().__init__()
        self.image_shape = tuple(image_shape)
        channels, height, width = (
            (1, *self.image_shape) if len(self.image_shape) == 2 else self.image_shape
        )
        # NatureCNN's feature-map sizes (kernel 8 stride 4, 4/2, 3/1):
        h1, w1 = (height - 8) // 4 + 1, (width - 8) // 4 + 1
        h2, w2 = (h1 - 4) // 2 + 1, (w1 - 4) // 2 + 1
        h3, w3 = h2 - 2, w2 - 2
        self.map_shape = (64, h3, w3)
        self.linear = nn.Sequential(
            nn.Linear(latent_size, features_dim),
            nn.ReLU(),
            nn.Linear(features_dim, 64 * h3 * w3),
            nn.ReLU(),
        )
        # Output paddings: a transposed convolution gives (in - 1) * s + k + p:
        pad_2 = (h1 - (2 * h2 + 2), w1 - (2 * w2 + 2))
        pad_1 = (height - (4 * h1 + 4), width - (4 * w1 + 4))
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, output_padding=pad_2),
            nn.ReLU(),
            nn.ConvTranspose2d(32, channels, kernel_size=8, stride=4, output_padding=pad_1),
        )

    def forward(self, latents):
        x = self.linear(latents).reshape(-1, *self.map_shape)
        return self.deconv(x).reshape(-1, *self.image_shape)


class RSSM(nn.Module):
    """
    Recurrent state-space model (DreamerV1, the notebook's): a deterministic
    state h (GRU) and a Gaussian stochastic state z.
    - recurrent: h_t = GRU(h_{t-1}, ELU(Linear([z_{t-1}, a_{t-1}])));
    - prior (transition): p(z_t | h_t);
    - posterior (representation): q(z_t | h_t, e_t), e_t the embedded
      observation.
    Both are Normal(mu, softplus(.) + min_std), from an MLP with one hidden
    layer.
    """

    def __init__(
        self, action_size, embed_size, stoch_size=30, deter_size=200, hidden_size=200, min_std=0.1
    ):
        super().__init__()
        self.stoch_size = stoch_size
        self.deter_size = deter_size
        self.min_std = min_std
        self.recurrent_input = nn.Linear(stoch_size + action_size, hidden_size)
        self.gru_cell = nn.GRUCell(hidden_size, deter_size)
        self.prior_net = _mlp(deter_size, hidden_size, 2 * stoch_size, n_layers=1)
        self.posterior_net = _mlp(
            deter_size + embed_size, hidden_size, 2 * stoch_size, n_layers=1
        )

    def initial_state(self, batch_size, device):
        """Zero (h, z) [batch_size, size]."""
        return (
            torch.zeros(batch_size, self.deter_size, device=device),
            torch.zeros(batch_size, self.stoch_size, device=device),
        )

    def recurrent(self, deter, stoch, action):
        """h_t from h_{t-1}, z_{t-1} and a_{t-1}."""
        x = F.elu(self.recurrent_input(torch.cat([stoch, action], dim=-1)))
        return self.gru_cell(x, deter)

    def _gaussian(self, net, x):
        stats, _ = net(x)
        mean, std = torch.chunk(stats, 2, dim=-1)
        dist = Normal(mean, F.softplus(std) + self.min_std)
        return dist, dist.rsample()

    def prior(self, deter):
        """p(z_t | h_t) and a reparameterized sample."""
        return self._gaussian(self.prior_net, deter)

    def posterior(self, deter, embed):
        """q(z_t | h_t, e_t) and a reparameterized sample."""
        return self._gaussian(self.posterior_net, torch.cat([deter, embed], dim=-1))


def make_decoder(observation_space, encoder, latent_size, hidden_size=200, decoder=None):
    """
    The decoder of an ObservationEncoder's observations, latents [N,
    latent_size] -> observations [N, *obs_shape]: the factory's module
    decoder(observation_space, latent_size) (required with an extractor),
    else the mirror of the default CNN for images (NatureCNNDecoder), else
    the notebook's MLP (MLPDecoder) for flat observations.
    """
    if decoder is not None:
        return decoder(observation_space, latent_size)
    if not (encoder.is_flat or encoder.is_default_cnn):
        raise ValueError(
            "A custom extractor needs its decoder: decoder(observation_space, "
            "latent_size) -> module mapping latents to observations."
        )
    if encoder.is_default_cnn:
        return NatureCNNDecoder(latent_size, encoder.obs_shape)
    return MLPDecoder(latent_size, encoder.obs_shape[0], hidden_size)
