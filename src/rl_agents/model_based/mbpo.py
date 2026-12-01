import numpy as np
import torch
import torch.nn.functional as F

from rl_agents.buffers.model_buffer import ModelReplayBuffer
from rl_agents.common.noises import OUNoise
from rl_agents.common.transitions import concat_batches
from rl_agents.common.utils import get_action_dim, get_space_type
from rl_agents.models.dynamics import DynamicsEnsemble

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Action spaces of MBPO (those of the off-policy agents):
ACTION_SPACES = ["Box", "Discrete", "MultiDiscrete", "MultiBinary"]


def executed_action(action, action_space):
    """
    The action the env executes, from an action tensor [N, action_dim] in
    the agents' format (see action_to_env), in the same flat format: the
    one-hot of the argmax per Discrete / MultiDiscrete sub-space (relaxed
    one-hots become hard), 0/1 for MultiBinary (threshold 0.5), the values
    clipped to the bounds for Box. It is the dynamics model's action input.
    """
    space_type = get_space_type(action_space)
    if space_type in ("Discrete", "MultiDiscrete"):
        nvec = [action_space.n] if space_type == "Discrete" else action_space.nvec
        parts = torch.split(action, [int(n) for n in np.ravel(nvec)], dim=-1)
        return torch.cat(
            [F.one_hot(p.argmax(-1), p.shape[-1]).to(action.dtype) for p in parts],
            dim=-1,
        )
    if space_type == "MultiBinary":
        return (action >= 0.5).to(action.dtype)
    if space_type == "Box":
        low = torch.as_tensor(
            action_space.low, dtype=action.dtype, device=action.device
        )
        high = torch.as_tensor(
            action_space.high, dtype=action.dtype, device=action.device
        )
        return torch.maximum(torch.minimum(action, high.reshape(-1)), low.reshape(-1))
    raise NotImplementedError(f"{space_type} action spaces are not supported by MBPO.")


# ######################## Model training ######################## #
# The training of DynamicsEnsemble (the models have no learning functions):
# the loss, the holdout errors and fit_dynamics, MBPO's procedure, also used
# by MAMBPO.

# MBPO's L2 weights of the ensemble's layers (hidden layers, then output):
WEIGHT_DECAYS = (2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4)


def layer_weight_decays(weight_decays, n_layers):
    """
    One L2 weight per ensemble layer: weight_decays (None: none), the last
    value repeated if there are more layers.
    """
    decays = [0.0] if weight_decays is None else list(weight_decays)
    decays += [decays[-1]] * (n_layers - len(decays))
    return decays[:n_layers]


def dynamics_loss(model, inputs, targets, binary_targets=None, weight_decays=None):
    """
    Training loss of a DynamicsEnsemble for inputs [E, N, input_size] and
    targets [E, N, output_size] (and binary targets [E, N, binary_size]): the
    Gaussian negative log-likelihood (without constants) of every model, the
    binary cross-entropy, the bound regularization of the log variance and
    the weight decay of each layer (weight_decays, one per layer).
    """
    mean, logvar, logits = model(inputs)
    nll = ((mean - targets).pow(2) * torch.exp(-logvar) + logvar).mean(dim=(1, 2))
    loss = nll.sum()
    if model.binary_size:
        bce = F.binary_cross_entropy_with_logits(logits, binary_targets, reduction="none")
        loss = loss + bce.mean(dim=(1, 2)).sum()
    loss = loss + 0.01 * (model.max_logvar.sum() - model.min_logvar.sum())
    decays = layer_weight_decays(weight_decays, len(model.layers))
    for layer, decay in zip(model.layers, decays):
        loss = loss + decay * 0.5 * layer.weight.pow(2).sum()
    return loss


@torch.no_grad()
def holdout_errors(model, inputs, targets, metric="mse"):
    """
    Error of each model of the ensemble [E] on inputs [N, input_size]: the
    mean squared error of its mean ("mse"), or the Gaussian negative
    log-likelihood without constants ("nll", which also measures the
    variance).
    """
    mean, logvar, _ = model(inputs)
    sq_error = (mean - targets.unsqueeze(0)).pow(2)
    if metric == "mse":
        return sq_error.mean(dim=(1, 2))
    return (sq_error * torch.exp(-logvar) + logvar).mean(dim=(1, 2))


def _model_weights(model):
    """A copy of the per-model parameters (the ensemble layers)."""
    return [
        (layer.weight.detach().clone(), layer.bias.detach().clone())
        for layer in model.layers
    ]


@torch.no_grad()
def _save_model_weights(model, weights, models):
    """Copies the current weights of the models (bool mask [E]) into weights."""
    for (w, b), layer in zip(weights, model.layers):
        w[models] = layer.weight[models]
        b[models] = layer.bias[models]


@torch.no_grad()
def _load_model_weights(model, weights):
    for (w, b), layer in zip(weights, model.layers):
        layer.weight.copy_(w)
        layer.bias.copy_(b)


def fit_dynamics(
    model,
    optimizer,
    inputs,
    targets,
    binary_targets=None,
    weight_decays=WEIGHT_DECAYS,
    batch_size=256,
    holdout_ratio=0.2,
    max_holdout=5000,
    max_epochs=None,
    patience=5,
    min_improvement=0.01,
    holdout_metric="mse",
):
    """
    Trains a DynamicsEnsemble with its optimizer on inputs [N, input_size]
    and targets [N, output_size] (and binary_targets [N, binary_size]), as
    MBPO:

    - the inputs are standardized with their mean and std (the model's
      input_mean and input_std);
    - a holdout set (holdout_ratio of the data, at most max_holdout rows) is
      kept out of training;
    - every epoch, each model goes through its own shuffle of the training
      rows, in batches of batch_size (dynamics_loss, with weight_decays per
      layer);
    - a model's weights are kept when its holdout error improves by more than
      min_improvement (relative); training stops after patience epochs
      without improvement of any model (or after max_epochs);
    - each model gets its best weights back, and the n_elites models with the
      lowest holdout error become the model's elites.

    holdout_metric is the holdout error: "mse" (MBPO), the mean squared error
    of the mean, or "nll", the Gaussian negative log-likelihood. The MSE
    stops improving once the mean is learned, so a single fit keeps the
    weights of that epoch, before the variance is learned (in MBPO, the
    repeated fits keep improving it); "nll" keeps improving while the
    variance is learned.

    Returns {"holdout_errors": [E], "elites": [n_elites], "epochs": int,
    "loss": the last training loss}.
    """
    if holdout_metric not in ("mse", "nll"):
        raise ValueError(
            f'holdout_metric must be "mse" or "nll", not {holdout_metric!r}.'
        )
    device = model.device
    inputs, targets = model._tensor(inputs), model._tensor(targets)
    if model.binary_size:
        if binary_targets is None:
            raise ValueError("binary_targets are needed (binary_size > 0).")
        binary_targets = model._tensor(binary_targets).reshape(
            len(inputs), model.binary_size
        )
    n_rows = len(inputs)

    # Input standardization (constant inputs keep a std of 1):
    with torch.no_grad():
        model.input_mean.copy_(inputs.mean(0))
        std = inputs.std(0)
        model.input_std.copy_(torch.where(std < 1e-12, torch.ones_like(std), std))

    # Holdout split:
    perm = torch.randperm(n_rows, device=device)
    n_holdout = min(int(n_rows * holdout_ratio), max_holdout)
    holdout, train = perm[:n_holdout], perm[n_holdout:]
    if n_holdout == 0 or len(train) == 0:
        raise ValueError(f"Too few rows ({n_rows}) for a holdout set and training.")

    best = torch.full((model.n_models,), float("inf"), device=device)
    best_weights = _model_weights(model)
    epochs_since_update, epoch, loss = 0, 0, torch.tensor(0.0)
    while True:
        # Each model goes through its own shuffle of the training rows:
        order = torch.stack(
            [
                train[torch.randperm(len(train), device=device)]
                for _ in range(model.n_models)
            ]
        )
        for start in range(0, len(train), batch_size):
            idx = order[:, start : start + batch_size]
            loss = dynamics_loss(
                model,
                inputs[idx],
                targets[idx],
                binary_targets[idx] if model.binary_size else None,
                weight_decays,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        epoch += 1

        # Keep the improved models' weights:
        errors = holdout_errors(model, inputs[holdout], targets[holdout], holdout_metric)
        improved = (best - errors) / best.abs().clamp(min=1e-12) > min_improvement
        improved |= torch.isinf(best)
        if improved.any():
            best = torch.where(improved, errors, best)
            _save_model_weights(model, best_weights, improved)
            epochs_since_update = 0
        else:
            epochs_since_update += 1
        if epochs_since_update > patience or (max_epochs and epoch >= max_epochs):
            break

    # Best weights back, then the elites:
    _load_model_weights(model, best_weights)
    errors = holdout_errors(model, inputs[holdout], targets[holdout], holdout_metric)
    model.elites.copy_(torch.argsort(errors)[: model.n_elites])
    return {
        "holdout_errors": errors.cpu().numpy(),
        "elites": model.elites.cpu().numpy(),
        "epochs": epoch,
        "loss": float(loss),
    }


class MBPO:
    """
    Model-Based Policy Optimization (https://arxiv.org/abs/1906.08253) around
    any off-policy agent (SAC as in the paper, TD3, DDPG): a dynamics
    ensemble (DynamicsEnsemble) is fit on the real transitions; short
    rollouts of the agent's policy in the model, branched from real states,
    fill a model buffer; the agent is updated on batches of real_ratio real
    transitions and model ones. The agent is used through act_tensor (the
    rollouts, explore=True: its sampling, or its exploration noise for DDPG
    and TD3) and update(batch).

    The training loop stays the user's (see ModelBasedRunner):

        agent = SAC(spec)
        buffer = ReplayBuffer(spec, gamma=0.99)  # n_step=1, push t
        mbpo = MBPO(spec, agent, termination_fn=..., gamma=0.99)
        ...
        buffer.push(obs, action, reward, next_obs, done, terminal, t=t)
        if step % 250 == 0:
            mbpo.train_model(buffer)
            mbpo.rollout(buffer)
        for _ in range(20):
            mbpo.update(buffer, batch_size=256)

    The model predicts the observation change and the reward from the
    observation and the executed action (executed_action: hard one-hots for
    relaxed actions, clipped Box values); the model buffer stores the
    agent's own action (e.g. the relaxed sample), as the real buffer does.

    Episode ends in the model:
    - termination_fn(obs, action, next_obs, t) -> terminated [N] (numpy
      arrays; action is the executed action, t the step's index in its
      episode, [N, 1], or None when the replay buffer has no t). Without
      termination_fn, a learned done head (a binary output of the ensemble)
      decides (probability > 0.5);
    - max_episode_steps: a branch reaching it is truncated (it ends, but the
      value still bootstraps), as the env's time limit. It needs t in the
      replay buffer.
    A branch ends at its first terminated or truncated step. To let the
    policy see the time, add it to the observation (e.g.
    gymnasium.wrappers.TimeAwareObservation).

    Flat Box observations only (no images); feedforward agents without
    action masks. The agent's exploration noise is used in the rollouts, a
    draw per branch; OUNoise (a process along an episode's steps) raises:
    use NormalNoise (DDPG's and TD3's default). Actors with their own
    transform_action_for_env (another action encoding) raise: the model is
    fit on executed_action, the default conversion, which would differ from
    what the env executes.
    """

    def __init__(
        self,
        spec,
        agent,
        termination_fn=None,
        max_episode_steps=None,
        rollout_length=1,
        rollout_batch_size=100_000,
        real_ratio=0.05,
        model_buffer_capacity=None,
        gamma=0.99,
        model_lr=1e-3,
        weight_decays=WEIGHT_DECAYS,
        model_kwargs=None,
        fit_kwargs=None,
    ):
        """
        Parameters
        ----------
        spec
            EnvSpec of the env (flat Box observations)
        agent
            An off-policy agent (SAC, TD3, DDPG or the like: act_tensor and
            update(batch)), feedforward, without masking, without OUNoise,
            with the default action format (no transform_action_for_env on
            its actor)
        termination_fn, optional
            termination_fn(obs, action, next_obs, t) -> terminated, see the
            class docstring, by default None (a learned done head)
        max_episode_steps, optional
            Steps after which a branch is truncated (the env's time limit),
            by default None (none)
        rollout_length, optional
            Steps of each rollout (k), by default 1 (an attribute, which can
            be scheduled during training)
        rollout_batch_size, optional
            Branches started at each rollout, by default 100_000 (MBPO)
        real_ratio, optional
            Fraction of real transitions in the agent's batches, by default
            0.05 (MBPO)
        model_buffer_capacity, optional
            Rows of the model buffer, by default None: 4 rollouts
            (4 * rollout_batch_size * rollout_length)
        gamma, optional
            Discount of the model transitions: the replay buffer's gamma
            (checked by train_model), by default 0.99
        model_lr, optional
            Adam learning rate of the dynamics ensemble, by default 1e-3
        weight_decays, optional
            L2 weight of each ensemble layer (hidden layers then the output
            layer; the last value is repeated), by default MBPO's
            (2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4); None: no decay
        model_kwargs, optional
            Keyword arguments of DynamicsEnsemble (its architecture: n_models,
            n_elites, width, n_layers), by default None (MBPO's)
        fit_kwargs, optional
            Keyword arguments of fit_dynamics (batch_size, holdout_ratio,
            max_epochs, patience, holdout_metric, ...), by default None
            (MBPO's)
        """
        obs_space, action_space = spec.observation_space, spec.action_space
        if get_space_type(obs_space) != "Box" or len(obs_space.shape) != 1:
            raise ValueError(f"MBPO needs flat Box observations, not {obs_space}.")
        if get_space_type(action_space) not in ACTION_SPACES:
            raise NotImplementedError(
                f"{get_space_type(action_space)} action spaces are not supported by MBPO."
            )
        if getattr(agent, "rec", False):
            raise ValueError("MBPO takes feedforward agents only (agent.rec).")
        if getattr(agent, "masking", False):
            raise ValueError(
                "MBPO does not support action masks (the model does not predict them)."
            )
        if isinstance(getattr(agent, "noise", None), OUNoise):
            raise ValueError(
                "MBPO does not support OUNoise: its process follows an episode's "
                "steps, which the model branches do not. Use NormalNoise (the "
                "default of DDPG and TD3)."
            )
        if hasattr(getattr(agent, "actor", None), "transform_action_for_env"):
            raise ValueError(
                "MBPO does not support actors with their own "
                "transform_action_for_env: the model is fit on the default "
                "conversion (executed_action), so it would learn from a "
                "different action than the env executes."
            )
        self.spec = spec
        self.agent = agent
        self.termination_fn = termination_fn
        self.max_episode_steps = max_episode_steps
        self.rollout_length = rollout_length
        self.rollout_batch_size = rollout_batch_size
        self.real_ratio = real_ratio
        self.gamma = gamma
        self.fit_kwargs = dict(fit_kwargs or {})

        self.obs_dim = int(obs_space.shape[0])
        self.action_dim = get_action_dim(action_space)
        # A learned done head without termination_fn:
        self.learn_done = termination_fn is None
        self.model = DynamicsEnsemble(
            self.obs_dim + self.action_dim,
            self.obs_dim + 1,  # observation change and reward
            binary_size=int(self.learn_done),
            device=DEVICE,
            **dict(model_kwargs or {}),
        )
        # The model's training (fit_dynamics) is MBPO's:
        self.model_optimizer = torch.optim.Adam(self.model.parameters(), lr=model_lr)
        self.weight_decays = weight_decays
        if model_buffer_capacity is None:
            model_buffer_capacity = 4 * rollout_batch_size * rollout_length
        self.model_buffer = ModelReplayBuffer(
            self.obs_dim, self.action_dim, model_buffer_capacity, gamma, DEVICE
        )

    # ------------------------- Model --------------------------- #

    def train_model(self, buffer):
        """
        Fits the dynamics ensemble on every transition of the replay buffer
        (a one-step ReplayBuffer, see fit_dynamics); returns its info.
        """
        if getattr(buffer, "n_step", 1) != 1:
            raise ValueError(
                "MBPO learns one-step dynamics: use a buffer with n_step=1."
            )
        if getattr(buffer, "gamma", self.gamma) != self.gamma:
            raise ValueError(
                f"MBPO's gamma ({self.gamma}) differs from the buffer's ({buffer.gamma})."
            )
        batch = buffer.sample_from_idxs(np.arange(len(buffer)))
        action = executed_action(batch.actions, self.spec.action_space)
        inputs = torch.cat([batch.observations, action], dim=-1)
        targets = torch.cat(
            [batch.next_observations - batch.observations, batch.rewards], dim=-1
        )
        binary = batch.terminals if self.learn_done else None
        return fit_dynamics(
            self.model,
            self.model_optimizer,
            inputs,
            targets,
            binary_targets=binary,
            weight_decays=self.weight_decays,
            **self.fit_kwargs,
        )

    # ------------------------ Rollouts ------------------------- #

    @torch.no_grad()
    def rollout(self, buffer):
        """
        rollout_batch_size branches of rollout_length steps in the model,
        from real observations of the replay buffer (sampled with
        replacement), with the agent's policy (act_tensor, explore=True: with
        its exploration noise, a draw per branch); the transitions
        go to the model buffer. Returns the number of transitions added.
        """
        idxs = np.random.randint(len(buffer), size=self.rollout_batch_size)
        start = buffer.sample_from_idxs(idxs)
        obs, t = start.observations, start.t
        if self.max_episode_steps is not None and t is None:
            raise ValueError(
                "max_episode_steps needs the episode step: push t to the replay buffer."
            )
        n_added = 0
        for _ in range(self.rollout_length):
            action, _ = self.agent.act_tensor(obs, explore=True)
            executed = executed_action(action, self.spec.action_space)
            outputs, done_probs = self.model.predict(torch.cat([obs, executed], dim=-1))
            next_obs = obs + outputs[:, : self.obs_dim]
            reward = outputs[:, self.obs_dim :]

            # Ends of the branches: terminations and the time limit:
            if self.termination_fn is not None:
                terminated = self.termination_fn(
                    obs.cpu().numpy(),
                    executed.cpu().numpy(),
                    next_obs.cpu().numpy(),
                    None if t is None else t.cpu().numpy(),
                )
                terminated = torch.as_tensor(
                    np.asarray(terminated, dtype=bool).reshape(-1, 1), device=obs.device
                )
            else:
                terminated = done_probs > 0.5
            if self.max_episode_steps is not None:
                truncated = t + 1 >= self.max_episode_steps
            else:
                truncated = torch.zeros_like(terminated)
            done = terminated | truncated

            self.model_buffer.add(
                obs, action, reward, next_obs, terminated.float(), done.float()
            )
            n_added += len(obs)
            alive = ~done[:, 0]
            if not alive.any():
                break
            obs = next_obs[alive]
            t = None if t is None else t[alive] + 1
        return n_added

    # ------------------------- Agent --------------------------- #

    def update(self, buffer, batch_size):
        """
        One agent update on batch_size transitions: real_ratio of them from
        the replay buffer, the rest from the model buffer (only real ones
        while the model buffer is empty). Returns the agent's update info.
        """
        n_model = 0
        if len(self.model_buffer) > 0:
            n_model = batch_size - int(round(batch_size * self.real_ratio))
        n_real = batch_size - n_model
        batches = []
        if n_real > 0:
            real = buffer.sample(n_real)
            real.t = None  # the model transitions have no t
            batches.append(real)
        if n_model > 0:
            batches.append(self.model_buffer.sample(n_model))
        batch = batches[0] if len(batches) == 1 else concat_batches(batches)
        return self.agent.update(batch)
