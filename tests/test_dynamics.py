"""
Tests of the learned dynamics: the ensemble layer and DynamicsEnsemble
(models/dynamics.py), trained by fit_dynamics (model_based/mbpo.py, the
models have no learning functions) on a known linear system (mean, noise
level, elites), learning a state-dependent variance and a binary output,
with the shapes, the log-variance bounds and the argument errors.

Needs torch. Run with `python tests/test_dynamics.py` or pytest.
"""

import numpy as np
import torch

from rl_agents.model_based.mbpo import fit_dynamics
from rl_agents.models.dynamics import DynamicsEnsemble, EnsembleLinear

DEVICE = torch.device("cpu")
# One Adam optimizer per model, kept across fits (as MBPO's):
OPTIMIZERS = {}


def fit(model, *args, **kwargs):
    """fit_dynamics with the model's optimizer (created at the first fit)."""
    if id(model) not in OPTIMIZERS:
        OPTIMIZERS[id(model)] = torch.optim.Adam(model.parameters(), lr=1e-3)
    return fit_dynamics(model, OPTIMIZERS[id(model)], *args, **kwargs)


def small_ensemble(input_size, output_size, **kwargs):
    kwargs = {"n_models": 5, "n_elites": 3, "width": 64, "n_layers": 2, **kwargs}
    return DynamicsEnsemble(input_size, output_size, device=DEVICE, **kwargs)


def test_ensemble_linear():
    """Each model applies its own weights to its own inputs."""
    torch.manual_seed(0)
    layer = EnsembleLinear(3, 4, 5)
    x = torch.randn(3, 10, 4)
    y = layer(x)
    assert y.shape == (3, 10, 5)
    for e in range(3):
        expected = x[e] @ layer.weight[e] + layer.bias[e]
        assert torch.allclose(y[e], expected, atol=1e-6)


def test_fit_linear_system():
    """
    y = x A + noise (std 0.05): the elites' holdout error is close to the
    noise, the elites are the models with the lowest error, the mean
    predicts x A on new inputs, and the samples have the noise's spread.
    """
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 3))
    x = rng.normal(size=(3000, 4)).astype(np.float32)
    y = (x @ A + 0.05 * rng.normal(size=(3000, 3))).astype(np.float32)
    model = small_ensemble(4, 3)
    info = fit(model, x, y, max_epochs=300, patience=20)

    errors, elites = info["holdout_errors"], info["elites"]
    assert len(set(elites.tolist())) == 3
    assert errors[elites].max() <= np.delete(errors, elites).min() + 1e-12
    assert errors[elites].max() < 0.05, errors

    x_new = rng.normal(size=(500, 4)).astype(np.float32)
    mean, probs = model.predict(x_new, deterministic=True)
    assert probs is None and mean.shape == (500, 3)
    assert ((mean.numpy() - x_new @ A) ** 2).mean() < 0.05
    sample, _ = model.predict(x_new)
    spread = (sample - mean).std().item()
    assert 0.01 < spread < 0.2, spread


def variance_data(n_rows=4000, seed=1):
    """y = x0 + noise with std 0.5 where x1 > 0, else 0.05."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_rows, 2)).astype(np.float32)
    std = np.where(x[:, 1] > 0, 0.5, 0.05)
    y = (x[:, :1] + std[:, None] * rng.normal(size=(n_rows, 1))).astype(np.float32)
    return x, y


def elite_variances(model, x):
    """Mean predicted variance of the elites where x1 > 0 and where x1 <= 0."""
    with torch.no_grad():
        _, logvar, _ = model(torch.as_tensor(x))
    var = logvar[model.elites].exp().mean(0)[:, 0].numpy()
    return var[x[:, 1] > 0].mean(), var[x[:, 1] <= 0].mean()


def test_learned_variance_repeated_fits():
    """
    With the default holdout metric (the MSE, as MBPO), a single fit keeps the
    weights of the epoch where the mean's error stopped improving, before the
    variance is learned; as in MBPO, repeated fits (warm-started) keep
    improving it, and the variance follows the noise.
    """
    torch.manual_seed(0)
    x, y = variance_data()
    model = small_ensemble(2, 1)
    for _ in range(60):
        fit(model, x, y, max_epochs=10)
    noisy, quiet = elite_variances(model, x)
    assert noisy > 4 * quiet, (noisy, quiet)


def test_learned_variance_nll():
    """With holdout_metric="nll", a single fit learns the variance."""
    torch.manual_seed(0)
    x, y = variance_data()
    model = small_ensemble(2, 1)
    fit(model, x, y, max_epochs=300, patience=20, holdout_metric="nll")
    noisy, quiet = elite_variances(model, x)
    assert noisy > 4 * quiet, (noisy, quiet)


def test_binary_output():
    """A binary output (done = x0 > 0.5) is learned with the Gaussian ones."""
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3000, 3)).astype(np.float32)
    y = x[:, :2].copy()
    done = (x[:, 0] > 0.5).astype(np.float32)
    model = small_ensemble(3, 2, binary_size=1)
    fit(model, x, y, binary_targets=done, max_epochs=200, patience=20)
    _, probs = model.predict(x, deterministic=True)
    assert probs.shape == (3000, 1)
    accuracy = ((probs[:, 0].numpy() > 0.5) == (done > 0.5)).mean()
    assert accuracy > 0.9, accuracy


def test_shapes_bounds_and_errors():
    torch.manual_seed(0)
    model = small_ensemble(4, 3, binary_size=2)
    x = torch.randn(10, 4)
    mean, logvar, logits = model(x)
    assert mean.shape == logvar.shape == (5, 10, 3) and logits.shape == (5, 10, 2)
    assert (logvar <= model.max_logvar).all() and (logvar >= model.min_logvar).all()
    # One input set per model:
    mean, _, _ = model(torch.randn(5, 10, 4))
    assert mean.shape == (5, 10, 3)
    outputs, probs = model.predict(x.numpy())
    assert outputs.shape == (10, 3) and probs.shape == (10, 2)
    for build, message in [
        (lambda: small_ensemble(4, 3, n_elites=6), "n_elites"),
        (lambda: fit(model, np.zeros((50, 4)), np.zeros((50, 3))), "binary_targets"),
    ]:
        try:
            build()
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f"no error: {message}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("All dynamics tests passed.")
