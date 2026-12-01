"""
Tests of the parts of Dreamer's world model (models/world_models.py): the
encoder through make_encoder (flat observations and the default CNN), the
decoders (NatureCNNDecoder lands on every image shape NatureCNN takes;
make_decoder's choice), the RSSM's steps, and the argument errors. The
world-model learning (observe with is_first resets, the loss) is Dreamer's
and is tested with it.

Needs torch. Run with `python tests/test_world_models.py` or pytest.
"""

import gymnasium
import numpy as np
import torch

from rl_agents.models.base import NatureCNN
from rl_agents.models.world_models import (
    MLPDecoder,
    NatureCNNDecoder,
    ObservationEncoder,
    RSSM,
    make_decoder,
)

VECTOR = gymnasium.spaces.Box(-1, 1, (4,), np.float32)
IMAGE = gymnasium.spaces.Box(0, 255, (3, 64, 64), np.uint8)


def test_nature_cnn_decoder_shapes():
    """The decoder mirrors NatureCNN and lands on the exact image shape."""
    for shape in [(3, 64, 64), (1, 84, 84), (3, 36, 37), (2, 50, 41), (45, 60)]:
        decoder = NatureCNNDecoder(latent_size=10, image_shape=shape)
        out = decoder(torch.randn(5, 10))
        assert out.shape == (5, *shape), (shape, out.shape)
        # Its feature map is the CNN's last one:
        channels = 1 if len(shape) == 2 else shape[0]
        cnn = NatureCNN(shape).cnn[:-1]  # without Flatten
        dummy = torch.zeros(1, channels, *shape[-2:])
        assert tuple(cnn(dummy).shape[1:]) == decoder.map_shape, shape


def test_encoders_and_decoders():
    """
    Flat observations: FlatEncoder, the notebook's MLP (embed_size) and an
    MLP decoder. Images: NatureCNN (512 features) and its mirror.
    """
    encoder = ObservationEncoder(VECTOR, hidden_size=16, embed_size=12)
    assert encoder.is_flat and encoder.output_size == 12
    assert encoder(torch.randn(3, 5, 4)).shape == (3, 5, 12)
    decoder = make_decoder(VECTOR, encoder, latent_size=24, hidden_size=16)
    assert isinstance(decoder, MLPDecoder)
    assert decoder(torch.randn(7, 24)).shape == (7, 4)

    images = ObservationEncoder(IMAGE)
    assert images.is_default_cnn and images.output_size == 512
    assert images.encoder.normalize_images  # uint8: /255 inside NatureCNN
    frames = torch.randint(0, 256, (2, 3, 3, 64, 64)).float()
    assert images.encoder.__class__ is NatureCNN
    assert images(frames).shape == (2, 3, 512)
    decoder = make_decoder(IMAGE, images, latent_size=24)
    assert isinstance(decoder, NatureCNNDecoder)
    assert decoder(torch.randn(6, 24)).shape == (6, 3, 64, 64)


def test_rssm_steps():
    """
    The recurrent step from a zero state, previous z and action is the same
    for every row; prior and posterior are Normal with std >= min_std and
    reparameterized samples.
    """
    torch.manual_seed(0)
    rssm = RSSM(action_size=2, embed_size=12, stoch_size=8, deter_size=16, hidden_size=16)
    deter, stoch = rssm.initial_state(3, torch.device("cpu"))
    assert deter.shape == (3, 16) and stoch.shape == (3, 8)
    deter = rssm.recurrent(deter, stoch, torch.zeros(3, 2))
    assert torch.allclose(deter[0], deter[1]) and torch.allclose(deter[0], deter[2])
    prior, z_prior = rssm.prior(deter)
    posterior, z_post = rssm.posterior(deter, torch.randn(3, 12))
    assert z_prior.shape == z_post.shape == (3, 8)
    assert (prior.scale >= 0.1).all() and (posterior.scale >= 0.1).all()
    z_post.sum().backward()  # the sample keeps the gradient
    assert rssm.posterior_net.input_layer.weight.grad is not None


def test_errors():
    """An extractor needs a decoder; non-flat non-image observations raise."""

    class Extractor(torch.nn.Module):
        def __init__(self, space):
            super().__init__()
            self.output_size = 8
            self.net = torch.nn.Linear(4, 8)

        def forward(self, x):
            return self.net(x)

    encoder = ObservationEncoder(VECTOR, extractor=Extractor)
    assert encoder.output_size == 8 and not (encoder.is_flat or encoder.is_default_cnn)
    try:
        make_decoder(VECTOR, encoder, latent_size=24)
    except ValueError as error:
        assert "decoder" in str(error)
    else:
        raise AssertionError("no error for an extractor without decoder")
    decoder = make_decoder(
        VECTOR, encoder, 24, decoder=lambda space, latent: torch.nn.Linear(latent, 4)
    )
    assert decoder(torch.zeros(3, 24)).shape == (3, 4)
    try:
        ObservationEncoder(gymnasium.spaces.Box(-1, 1, (2, 3)))
    except ValueError as error:
        assert "does not match" in str(error)
    else:
        raise AssertionError("no error for non-flat observations")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("All world-model tests passed.")
