import numpy as np
import torch
import torch.nn as nn

from rl_agents.common.utils import get_obs_shape, is_image_space

# %%%%%%%%%%%%%%%%%%%%  FILE HEADER  %%%%%%%%%%%%%%%%%%%%%%%%%%%%
# This file includes the parts that actors and critics are built from:
#   observation -> encoder -> torso -> features
# 1. Feedforward torso (MLP) - BaseMLPNet
# 2. Recurrent torso (GRU or LSTM) - BaseRecNet
# 3. Encoders: FlatEncoder (flat observations, the default) and NatureCNN
#    (images); a custom feature extractor is an encoder too. make_encoder
#    picks the encoder of the default networks, and encode applies one to
#    observations with batch (and sequence) dimensions.
# The heads (models/heads.py) map the features to actions, and the critics
# (models/critics.py) to values. All torsos return (output, hidden), with
# hidden None for feedforward ones, so recurrent and feedforward networks are
# handled the same way.
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

def get_activation(activation_func):
    """Activation function from "relu", "tanh" or a function."""
    if activation_func == "tanh":
        return torch.tanh
    if activation_func == "relu":
        return torch.relu
    return activation_func


class BaseMLPNet(nn.Module):
    """
    Feedforward network (MLP) with n_layers hidden layers (2, or 4 with D2RL
    skip connections, https://arxiv.org/abs/2010.09163), and an output layer
    of output_size units. Without output_size it is a torso: it outputs the
    last hidden layer (output_size = hidden_size), for a head to follow.
    Inputs are [batch, dim] or [batch, seq_len, dim].
    """

    def __init__(
        self, input_size, hidden_size, output_size=None, d2rl=False, **kwargs
    ):
        super().__init__()
        # Save important parameters:
        self.d2rl = d2rl
        default_value = 2 if not self.d2rl else 4
        n_layers = kwargs.get("n_layers", default_value)
        self.activation_func = get_activation(kwargs.get("activation_func", "relu"))

        # Input size of the hidden layers (D2RL concatenates the network input):
        hidden_in = input_size + hidden_size if self.d2rl else hidden_size
        # Build network:
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.hidden_modules = nn.ModuleList()
        for i in range(n_layers - 1):
            self.hidden_modules.append(nn.Linear(hidden_in, hidden_size))
        # Output layer (none for a torso):
        self.linear_out = None
        if output_size is not None:
            self.linear_out = nn.Linear(hidden_size, output_size)
        self.output_size = hidden_size if output_size is None else output_size

    def forward(self, x_in, **kwargs):
        """
        Output for the input tensor x_in, and None as hidden state.
        """
        x = self.activation_func(self.input_layer(x_in))
        # hidden layers:
        for hidden_layer in self.hidden_modules:
            if self.d2rl:
                x = torch.cat([x, x_in], dim=-1)
            x = self.activation_func(hidden_layer(x))
        # output layer:
        if self.linear_out is not None:
            x = self.linear_out(x)
        # No hidden state:
        return x, None

    def init_state(self, *args, **kwargs):
        """No hidden state for feedforward networks."""
        return None


class BaseRecNet(nn.Module):
    """
    Recurrent network: a fully connected layer and a GRU or LSTM layer (in that
    order, or the recurrent one first with rec_first), then the remaining
    hidden layers, with optional D2RL skip connections, and an output layer of
    output_size units. Without output_size it is a torso: it outputs the last
    hidden layer (output_size = hidden_size), for a head to follow.
    Inputs are batch_first [batch, seq_len, dim]; hidden states are
    [1, batch, hidden] (GRU) or [hx, cx] (LSTM).
    """

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size=None,
        d2rl=False,
        rec_type="gru",
        rec_first=False,
        **kwargs,
    ):
        super().__init__()

        # Save important parameters:
        self.d2rl = d2rl
        default_value = 2 if not self.d2rl else 4
        n_layers = kwargs.get("n_layers", default_value)
        self.rec_first = rec_first
        self.rec_type = rec_type
        rec_layer = nn.LSTM if rec_type == "lstm" else nn.GRU
        self.activation_func = get_activation(kwargs.get("activation_func", "relu"))

        # Input size of the hidden layers (D2RL concatenates the network input):
        hidden_in = input_size + hidden_size if self.d2rl else hidden_size
        # Input sizes of the first linear layer and of the recurrent layer:
        input_linear_1 = hidden_in if self.rec_first else input_size
        input_rec = input_size if self.rec_first else hidden_in

        # Build network:
        self.linear1 = nn.Linear(input_linear_1, hidden_size)
        self.rec_layer = rec_layer(input_rec, hidden_size, batch_first=True)
        self.hidden_modules = nn.ModuleList()
        for i in range(n_layers - 2):
            self.hidden_modules.append(nn.Linear(hidden_in, hidden_size))
        # Output layer (none for a torso):
        self.linearOut = None
        if output_size is not None:
            self.linearOut = nn.Linear(hidden_size, output_size)
        self.output_size = hidden_size if output_size is None else output_size

        # Learnable initial hidden state, starting at zeros:
        self.h_0 = nn.Parameter(torch.zeros(hidden_size))
        if self.rec_type == "lstm":
            self.c_0 = nn.Parameter(torch.zeros(hidden_size))

    def init_state(self, batch_size):
        """
        Initial hidden state for batch_size sequences: [1, batch, hidden] (GRU)
        or [hx, cx] (LSTM).
        """
        h_0 = self.h_0.repeat(1, batch_size, 1)

        if self.rec_type == "lstm":
            c_0 = self.c_0.repeat(1, batch_size, 1)
            hidden = [h_0, c_0]
        else:
            hidden = h_0
        return hidden

    def forward(self, x_in, hidden=None, **kwargs):
        """
        Output for the input tensor x_in [batch, seq_len, dim], and the new
        hidden state. Without a hidden state, starts from init_state.
        """
        if hidden is None:
            batch_size = x_in.shape[0]
            hidden = self.init_state(batch_size)

        # First two layers (recurrent and linear, in either order):
        if self.rec_first:
            x, new_hidden = self.rec_layer(x_in, hidden)
            if self.d2rl:
                x = torch.cat([x, x_in], dim=-1)
            x = self.activation_func(self.linear1(x))
        else:
            x = self.activation_func(self.linear1(x_in))
            if self.d2rl:
                x = torch.cat([x, x_in], dim=-1)
            x, new_hidden = self.rec_layer(x, hidden)
        # Remaining hidden layers:
        for hidden_layer in self.hidden_modules:
            if self.d2rl:
                x = torch.cat([x, x_in], dim=-1)
            x = self.activation_func(hidden_layer(x))
        # Output layer:
        if self.linearOut is not None:
            x = self.linearOut(x)
        return x, new_hidden


def get_output_size(module, name="network"):
    """
    Output size of a module from its output_size attribute (required for
    feature extractors).
    """
    output_size = getattr(module, "output_size", None)
    if output_size is None:
        raise ValueError(
            f"The {name} ({type(module).__name__}) must have an output_size "
            "attribute, the size of its output (e.g. self.output_size = 64 in "
            "its __init__)."
        )
    return int(output_size)


class NatureCNN(nn.Module):
    """
    CNN of the Nature DQN paper (https://www.nature.com/articles/nature14236),
    as SB3's NatureCNN: three convolutions, flatten, then a linear layer to
    features_dim, all with ReLU. Maps images [N, C, H, W] (or [N, H, W],
    given a single channel) to features [N, features_dim]. Images are taken
    channels first; normalize_images divides them by 255 (for uint8 images).
    """

    def __init__(self, image_shape, normalize_images=False, features_dim=512):
        super().__init__()
        image_shape = tuple(image_shape)
        if len(image_shape) not in (2, 3):
            raise ValueError(
                f"The default CNN takes (C, H, W) or (H, W) images, not {image_shape}."
            )
        self.add_channel = len(image_shape) == 2
        channels, height, width = (1, *image_shape) if self.add_channel else image_shape
        if height < 36 or width < 36:
            raise ValueError(
                f"Image shape {image_shape} is too small for the default CNN "
                "(needs (C, H, W) with H, W >= 36; transpose (H, W, C) images). "
                "Design your own CNN and pass it as actor_extractor / "
                "critic_extractor."
            )
        self.normalize_images = normalize_images
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flatten = self.cnn(torch.zeros(1, channels, height, width)).shape[-1]
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())
        self.output_size = features_dim

    def forward(self, x):
        if self.add_channel:
            x = x.unsqueeze(1)
        if self.normalize_images:
            x = x / 255.0
        return self.linear(self.cnn(x))


class FlatEncoder(nn.Module):
    """
    Default encoder for flat observations, obs_shape (dim,): passes them as
    they are (output_size = dim). Other shapes raise an error: images go to
    the default CNN, and other observations need an extractor.
    """

    def __init__(self, obs_shape):
        super().__init__()
        obs_shape = tuple(obs_shape)
        if len(obs_shape) != 1:
            raise ValueError(
                f"Received observation shape {obs_shape} does not match the "
                "network input: the default networks take flat observations "
                "[batch, num_states]. Pass cnn=True for images (C, H, W) or "
                "(H, W), an extractor to process them, or reshape them in the env."
            )
        self.output_size = obs_shape[0]

    def forward(self, x):
        return x


def make_encoder(observation_space, extractor=None, cnn=None, normalize_images=None):
    """
    Encoder of the default networks for observation_space:
    - a new module of the extractor factory (one call), if given; it must
      have an output_size attribute;
    - else the default CNN (NatureCNN) for images: cnn=None uses it for 3-D
      uint8 observations with bounds 0-255 (is_image_space), cnn=True for any
      (C, H, W) or (H, W) observation, cnn=False never. normalize_images
      divides the images by 255 inside it (None: for uint8 observations;
      True raises without the default CNN);
    - else FlatEncoder: the observations must be flat.
    """
    if extractor is not None and cnn is True:
        raise ValueError(
            "cnn=True and a feature extractor were both given: use one of them."
        )
    use_cnn = extractor is None and (
        is_image_space(observation_space) if cnn is None else cnn
    )
    if normalize_images and not use_cnn:
        raise ValueError(
            "normalize_images=True only applies to the default CNN "
            "(cnn=True, or image observations with cnn=None)."
        )
    obs_shape = get_obs_shape(observation_space)
    if extractor is not None:
        encoder = extractor(observation_space)
        get_output_size(encoder, "extractor")
        return encoder
    if use_cnn:
        if normalize_images is None:
            normalize_images = np.dtype(observation_space.dtype) == np.uint8
        return NatureCNN(obs_shape, bool(normalize_images))
    return FlatEncoder(obs_shape)


def encode(encoder, obs, obs_shape):
    """
    Features [batch, (seq_len,) output_size] of observations
    [batch, (seq_len,) *obs_shape]. The encoder maps [N, *obs_shape] to
    [N, output_size], so the leading dimensions are merged for it and split
    again after.
    """
    lead_shape = obs.shape[: obs.dim() - len(obs_shape)]
    features = encoder(obs.reshape(-1, *obs_shape))
    return features.reshape(*lead_shape, -1)
