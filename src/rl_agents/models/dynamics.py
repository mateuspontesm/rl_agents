import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ########################### FILE HEADER ########################## #
# Learned dynamics for model-based RL (MBPO, https://arxiv.org/abs/1906.08253):
# 1. EnsembleLinear - E linear layers applied in parallel, [E, N, in] -> [E, N, out]
# 2. DynamicsEnsemble - an ensemble of probabilistic MLPs: a Gaussian over the
#    continuous outputs (e.g. the observation change and the reward) and,
#    optionally, Bernoulli logits for binary outputs (e.g. the done flag),
#    and predict (a sample of a random elite per row).
# It is generic over flat inputs and outputs: the model-based agents build
# them from the observations and actions. The model has no learning
# function: its training (loss, optimizer, holdout early stopping, elites)
# is fit_dynamics in model_based/mbpo.py.
# ################################################################## #


class EnsembleLinear(nn.Module):
    """
    n_models linear layers applied in parallel: [E, N, in_size] ->
    [E, N, out_size]. Weights are initialized from a truncated normal with
    std 1 / (2 sqrt(in_size)), as in MBPO.
    """

    def __init__(self, n_models, in_size, out_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_models, in_size, out_size))
        self.bias = nn.Parameter(torch.zeros(n_models, 1, out_size))
        std = 1.0 / (2.0 * np.sqrt(in_size))
        nn.init.trunc_normal_(self.weight, std=std, a=-2 * std, b=2 * std)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class DynamicsEnsemble(nn.Module):
    """
    An ensemble of n_models probabilistic MLPs (n_layers hidden layers of
    width units, SiLU activations), each mapping inputs [N, input_size] to:
    - a Gaussian over output_size continuous outputs, its mean and log
      variance; the log variance is softly kept within learned bounds
      (max_logvar, min_logvar), as in PETS / MBPO;
    - binary_size Bernoulli logits (e.g. the done flag), trained with binary
      cross-entropy (none by default).

    The inputs are standardized with the input_mean and input_std buffers,
    and predict samples, for each row, from a random model of the elites
    buffer: both are set by the training (fit_dynamics in
    model_based/mbpo.py, which also owns the optimizer).

        model = DynamicsEnsemble(obs_dim + action_dim, obs_dim + 1, binary_size=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        info = fit_dynamics(model, optimizer, inputs, targets, binary_targets=dones)
        outputs, done_probs = model.predict(inputs)
    """

    def __init__(
        self,
        input_size,
        output_size,
        binary_size=0,
        n_models=7,
        n_elites=5,
        width=200,
        n_layers=4,
        device=None,
    ):
        """
        Parameters
        ----------
        input_size
            Size of a flat input row
        output_size
            Number of continuous (Gaussian) outputs
        binary_size, optional
            Number of binary (Bernoulli) outputs, by default 0
        n_models, optional
            Number of models in the ensemble, by default 7 (MBPO)
        n_elites, optional
            Number of models used by predict, the best on the holdout set, by
            default 5 (MBPO)
        width, optional
            Units of the hidden layers, by default 200 (MBPO)
        n_layers, optional
            Number of hidden layers, by default 4 (MBPO)
        device, optional
            Device of the model, by default None (cuda if available)
        """
        super().__init__()
        if not 0 < n_elites <= n_models:
            raise ValueError(f"n_elites must be in [1, n_models], got {n_elites}.")
        self.input_size = input_size
        self.output_size = output_size
        self.binary_size = binary_size
        self.n_models = n_models
        self.n_elites = n_elites
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        sizes = [input_size] + [width] * n_layers + [2 * output_size + binary_size]
        self.layers = nn.ModuleList(
            EnsembleLinear(n_models, a, b) for a, b in zip(sizes[:-1], sizes[1:])
        )
        # Learned bounds of the log variance (shared by the models):
        self.max_logvar = nn.Parameter(torch.full((1, 1, output_size), 0.5))
        self.min_logvar = nn.Parameter(torch.full((1, 1, output_size), -10.0))
        # Input standardization (set by the training):
        self.register_buffer("input_mean", torch.zeros(input_size))
        self.register_buffer("input_std", torch.ones(input_size))
        # The models used by predict (set by the training):
        self.register_buffer("elites", torch.arange(n_elites))

        self.to(self.device)

    # ------------------------- Forward ------------------------- #

    def forward(self, inputs):
        """
        Mean and log variance [E, N, output_size] and the binary logits
        [E, N, binary_size] (None without binary outputs) of every model, for
        inputs [N, input_size] (the same for every model) or [E, N,
        input_size] (one set per model).
        """
        x = (inputs - self.input_mean) / self.input_std
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.n_models, *x.shape)
        for layer in self.layers[:-1]:
            x = F.silu(layer(x))
        out = self.layers[-1](x)
        mean = out[..., : self.output_size]
        logvar = out[..., self.output_size : 2 * self.output_size]
        # Soft bounds (differentiable, as in PETS):
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        logits = out[..., 2 * self.output_size :] if self.binary_size else None
        return mean, logvar, logits

    def _tensor(self, x):
        """Arrays or tensors as float32 tensors on the model's device."""
        if torch.is_tensor(x):
            return x.to(self.device, torch.float32)
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    # ------------------------ Prediction ----------------------- #

    @torch.no_grad()
    def predict(self, inputs, deterministic=False):
        """
        Outputs [N, output_size] for inputs [N, input_size]: for each row, a
        random elite's Gaussian sample (its mean if deterministic); and the
        binary probabilities [N, binary_size] of the same elite (None without
        binary outputs).
        """
        inputs = self._tensor(inputs)
        mean, logvar, logits = self(inputs)
        rows = torch.arange(len(inputs), device=self.device)
        chosen = self.elites[
            torch.randint(self.n_elites, (len(inputs),), device=self.device)
        ]
        mean, logvar = mean[chosen, rows], logvar[chosen, rows]
        outputs = (
            mean
            if deterministic
            else mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
        )
        probs = torch.sigmoid(logits[chosen, rows]) if self.binary_size else None
        return outputs, probs
