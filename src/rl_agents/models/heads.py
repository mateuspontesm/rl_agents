import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_agents.common.relaxed_categorical import SoftOneHotCategorical
from rl_agents.common.truncated_normal import TruncatedNormal
from rl_agents.common.utils import get_flat_dim, get_space_type

# ########################### FILE HEADER ########################## #
# Action heads: each maps features [batch, (seq_len,) features_size] (from a
# torso) to actions [batch, (seq_len,) action_size] in the agents' format,
# with its own output layer and distribution:
# 1. OneHotCategoricalHead - Discrete / MultiDiscrete, one-hot actions
# 2. CategoricalHead - Discrete / MultiDiscrete, index actions (for users)
# 3. BernoulliHead - MultiBinary
# 4. GaussianHead - Box, unbounded Gaussian
# 5. TruncatedGaussianHead - Box, Gaussian truncated to the bounds
# 6. SquashedGaussianHead - Box, tanh-squashed Gaussian (SAC)
# 7. DeterministicHead - Box, tanh scaled to the bounds (DDPG, TD3)
# 8. RelaxedOneHotCategoricalHead - Discrete / MultiDiscrete, Gumbel-Softmax
# 9. RelaxedBernoulliHead - MultiBinary, relaxed Bernoulli
# 10. TupleHead - Tuple, one head per part
# 11. StraightThroughOneHotHead - Discrete / MultiDiscrete, hard one-hot
#     samples with the probabilities' gradient (Dreamer's st option)
# The Gaussian heads (4-6) take state_dependent_std: the std from the output
# layer (softplus or sigmoid, plus min_std, as Dreamer's actors) instead of
# a learned parameter (the default, as PPO, A2C and SAC use them).
# All heads are called the same way: act(features, action_mask, explore),
# evaluate(features, action, action_mask) and act_and_evaluate(features,
# action_mask, explore); what is specific to a head (bounds, temperature) is
# given to its constructor. The default actors (models/actors.py) choose
# their heads; make_squashed_head picks SAC's.
# ################################################################## #


def mask_logits(logits, action_mask):
    """Logits with the masked actions (action_mask == 0) set to -1e10."""
    if action_mask is None:
        return logits
    action_mask = torch.as_tensor(action_mask, device=logits.device)
    return logits.masked_fill(action_mask == 0, -1e10)


def _sum_parts(values):
    """Sum of per-part values [..] into [..., 1]."""
    return torch.stack(values, dim=-1).sum(-1, keepdim=True)


def _sizes(nvec):
    """Sizes of the sub-spaces, as a list of ints."""
    return [int(n) for n in np.atleast_1d(nvec)]


class ActionHead(nn.Module):
    """
    Base class of the heads. A head maps features [batch, (seq_len,)
    features_size] to actions [batch, (seq_len,) action_size] with its own
    output layer and distribution. Subclasses set:
    - action_size: the size of an action (as stored in the buffers);
    - mask_size: the size of the action masks it reads (its logits for the
      discrete heads; masks are ignored by the Box heads);
    and implement act and evaluate. act_and_evaluate defaults to act then
    evaluate; the library's heads override it to build their distribution
    once (from private _dist(s), _sample and _evaluate helpers).
    Log probabilities and entropies are [batch, (seq_len,) 1], summed over the
    parts of the action. Heads that do not use action masks ignore them.
    """

    action_size: int
    mask_size: int

    def act(self, features, action_mask=None, explore=False):
        """Action: sampled if explore, else the most likely (or the mean)."""
        raise NotImplementedError

    def evaluate(self, features, action, action_mask=None):
        """Log probability of the given actions and the entropy."""
        raise NotImplementedError

    def act_and_evaluate(self, features, action_mask=None, explore=False):
        """
        Action (as act), its log probability and the entropy (as evaluate),
        from one pass over the features (SAC's actor loss and soft targets).
        """
        action = self.act(features, action_mask, explore=explore)
        log_prob, entropy = self.evaluate(features, action, action_mask)
        return action, log_prob, entropy

    def logits(self, features):
        """
        Raw output of the output layer, before masking and the activation
        (for the logit regulariser of DDPG and TD3, logit_reg). Implemented
        by the deterministic and relaxed heads.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no logits (needed by logit_reg)."
        )


class OneHotCategoricalHead(ActionHead):
    """
    Discrete (nvec=[n]) and MultiDiscrete (nvec) spaces: one OneHotCategorical
    per sub-space, with one-hot actions concatenated: [0, 1, 0, 0, 1, 0] for
    nvec [2, 4]. The default for PPO and A2C.
    """

    def __init__(self, features_size, nvec):
        super().__init__()
        self.nvec = _sizes(nvec)
        self.action_size = self.mask_size = sum(self.nvec)
        self.linear = nn.Linear(features_size, self.action_size)

    def _dists(self, features, action_mask=None):
        logits = mask_logits(self.linear(features), action_mask)
        return [
            torch.distributions.OneHotCategorical(logits=lg)
            for lg in torch.split(logits, self.nvec, dim=-1)
        ]

    def _sample(self, dists, explore):
        if explore:
            parts = [d.sample() for d in dists]
        else:
            parts = [F.one_hot(d.probs.argmax(-1), d.probs.shape[-1]) for d in dists]
        return torch.cat(parts, dim=-1).float()

    def _evaluate(self, dists, action):
        parts = torch.split(action, self.nvec, dim=-1)
        log_prob = _sum_parts([d.log_prob(a) for d, a in zip(dists, parts)])
        entropy = _sum_parts([d.entropy() for d in dists])
        return log_prob, entropy

    def act(self, features, action_mask=None, explore=False):
        return self._sample(self._dists(features, action_mask), explore)

    def evaluate(self, features, action, action_mask=None):
        return self._evaluate(self._dists(features, action_mask), action)

    def act_and_evaluate(self, features, action_mask=None, explore=False):
        # One distribution for the action, its log probability and entropy:
        dists = self._dists(features, action_mask)
        action = self._sample(dists, explore)
        return (action, *self._evaluate(dists, action))


class StraightThroughOneHotHead(OneHotCategoricalHead):
    """
    Discrete (nvec=[n]) and MultiDiscrete (nvec) spaces: one-hot actions as
    OneHotCategoricalHead, sampled with the straight-through estimator when
    explore (OneHotCategoricalStraightThrough: the hard one-hot forward, the
    gradient of the probabilities backward), so a loss on the action reaches
    the logits (Dreamer's "st" option). The greedy action is the argmax; the
    log probability (of the hard action) and the entropy are the
    categorical's, exact.
    """

    def _dists(self, features, action_mask=None):
        logits = mask_logits(self.linear(features), action_mask)
        return [
            torch.distributions.OneHotCategoricalStraightThrough(logits=lg)
            for lg in torch.split(logits, self.nvec, dim=-1)
        ]

    def _sample(self, dists, explore):
        if explore:
            return torch.cat([d.rsample() for d in dists], dim=-1)
        return super()._sample(dists, explore)


class CategoricalHead(ActionHead):
    """
    Discrete (nvec=[n]) and MultiDiscrete (nvec) spaces with index actions:
    [1, 2] for nvec [2, 4]. Not a default (the agents use one-hot actions):
    for custom actors, which then also convert the actions for the env
    (transform_action_for_env).
    """

    def __init__(self, features_size, nvec):
        super().__init__()
        self.nvec = _sizes(nvec)
        self.action_size = len(self.nvec)
        self.mask_size = sum(self.nvec)
        self.linear = nn.Linear(features_size, self.mask_size)

    def _dists(self, features, action_mask=None):
        logits = mask_logits(self.linear(features), action_mask)
        return [
            torch.distributions.Categorical(logits=lg)
            for lg in torch.split(logits, self.nvec, dim=-1)
        ]

    def _sample(self, dists, explore):
        if explore:
            parts = [d.sample() for d in dists]
        else:
            parts = [d.probs.argmax(-1) for d in dists]
        return torch.stack(parts, dim=-1).float()

    def _evaluate(self, dists, action):
        parts = action.long().unbind(-1)
        log_prob = _sum_parts([d.log_prob(a) for d, a in zip(dists, parts)])
        entropy = _sum_parts([d.entropy() for d in dists])
        return log_prob, entropy

    def act(self, features, action_mask=None, explore=False):
        return self._sample(self._dists(features, action_mask), explore)

    def evaluate(self, features, action, action_mask=None):
        return self._evaluate(self._dists(features, action_mask), action)

    def act_and_evaluate(self, features, action_mask=None, explore=False):
        # One distribution for the action, its log probability and entropy:
        dists = self._dists(features, action_mask)
        action = self._sample(dists, explore)
        return (action, *self._evaluate(dists, action))

    def transform_action_for_env(self, action):
        """Indices for the env: an int (Discrete) or an int array."""
        index = np.asarray(action).astype(np.int64)
        if len(self.nvec) == 1:
            index = index[..., 0]
        return int(index) if index.ndim == 0 else index


class BernoulliHead(ActionHead):
    """
    MultiBinary spaces: one Bernoulli per action, [0, 1, 0, 0, 1, 1]. The
    default for PPO and A2C.
    """

    def __init__(self, features_size, n):
        super().__init__()
        self.action_size = self.mask_size = int(n)
        self.linear = nn.Linear(features_size, self.action_size)

    def _dist(self, features, action_mask=None):
        logits = mask_logits(self.linear(features), action_mask)
        return torch.distributions.Bernoulli(logits=logits)

    def _sample(self, dist, explore):
        if explore:
            return dist.sample()
        return (dist.probs >= 0.5).float()

    def _evaluate(self, dist, action):
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        return log_prob, dist.entropy().sum(-1, keepdim=True)

    def act(self, features, action_mask=None, explore=False):
        return self._sample(self._dist(features, action_mask), explore)

    def evaluate(self, features, action, action_mask=None):
        return self._evaluate(self._dist(features, action_mask), action)

    def act_and_evaluate(self, features, action_mask=None, explore=False):
        # One distribution for the action, its log probability and entropy:
        dist = self._dist(features, action_mask)
        action = self._sample(dist, explore)
        return (action, *self._evaluate(dist, action))


class GaussianHead(ActionHead):
    """
    Box spaces: an unbounded Gaussian, [0.5, 1.5]. The output layer gives the
    mean; the std is softplus(log_std), a learned parameter independent of the
    state, or, with state_dependent_std, softplus of a second half of the
    output layer plus min_std (Dreamer's "normal" actor). Samples are
    reparameterized (rsample: the same values as sample, with the gradient).
    Actions are not clipped (transform_action_for_env clips them for the
    env). The default for PPO and A2C.
    """

    def __init__(self, features_size, action_size, state_dependent_std=False, min_std=0.1):
        super().__init__()
        self.action_size = self.mask_size = int(action_size)
        self.state_dependent_std = state_dependent_std
        self.min_std = min_std
        n_outputs = 2 * self.action_size if state_dependent_std else self.action_size
        self.linear = nn.Linear(features_size, n_outputs)
        if not state_dependent_std:
            self.log_std = nn.Parameter(torch.zeros(1, self.action_size))

    def _mean_std(self, features):
        if self.state_dependent_std:
            mu, raw_std = torch.chunk(self.linear(features), 2, dim=-1)
            return mu, F.softplus(raw_std) + self.min_std
        return self.linear(features), F.softplus(self.log_std)

    def _dist(self, features):
        mu, std = self._mean_std(features)
        return torch.distributions.Normal(mu, std)

    def _sample(self, dist, explore):
        return dist.rsample() if explore else dist.mean

    def _evaluate(self, dist, action):
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        return log_prob, dist.entropy().sum(-1, keepdim=True)

    def act(self, features, action_mask=None, explore=False):
        return self._sample(self._dist(features), explore)

    def evaluate(self, features, action, action_mask=None):
        return self._evaluate(self._dist(features), action)

    def act_and_evaluate(self, features, action_mask=None, explore=False):
        # One distribution for the action, its log probability and entropy:
        dist = self._dist(features)
        action = self._sample(dist, explore)
        return (action, *self._evaluate(dist, action))


class TruncatedGaussianHead(GaussianHead):
    """
    Box spaces: a Gaussian truncated to [low, high], [0.5, 1.5], always within
    the bounds. The mean is clamped to [low - k * std, high + k * std]
    (k = mean_clamp_stds): further out, the mass inside the bounds underflows
    in float32 and the samples and log probabilities become inf/NaN. A
    clamped mean gets no gradient while it is out of that range.

    With state_dependent_std (Dreamer's "trunc_normal" actor), both come
    from the output layer, in the bounds' scale (half-range s, center c):
    mean tanh(.) * s + c, always inside the bounds (no clamp needed), and
    std (2 sigmoid(. / 2) + min_std) * s.
    """

    mean_clamp_stds = 3.0

    def __init__(self, features_size, low, high, state_dependent_std=False, min_std=0.1):
        low = torch.as_tensor(np.asarray(low, np.float32).reshape(-1))
        high = torch.as_tensor(np.asarray(high, np.float32).reshape(-1))
        super().__init__(features_size, low.numel(), state_dependent_std, min_std)
        self.register_buffer("low", low)
        self.register_buffer("high", high)

    def _dist(self, features):
        if self.state_dependent_std:
            mu, raw_std = torch.chunk(self.linear(features), 2, dim=-1)
            scale, offset = (self.high - self.low) / 2, (self.high + self.low) / 2
            mean = torch.tanh(mu) * scale + offset
            std = (2 * torch.sigmoid(raw_std / 2) + self.min_std) * scale
            return TruncatedNormal(mean, std, self.low, self.high)
        mu, std = self._mean_std(features)
        k = self.mean_clamp_stds
        mu = torch.min(mu, self.high + k * std)
        mu = torch.max(mu, self.low - k * std)
        return TruncatedNormal(mu, std, self.low, self.high)


class SquashedGaussianHead(ActionHead):
    """
    Box spaces: a tanh-squashed Gaussian scaled to [low, high] (SAC). The
    output layer gives the mean of the Gaussian before the tanh; the std is
    softplus(log_std), a learned parameter independent of the state, or,
    with state_dependent_std (Dreamer's "tanh_normal" actor), softplus of a
    second half of the output layer plus min_std, the mean bounded to
    5 tanh(. / 5). act_and_evaluate samples with the reparameterization
    trick.
    """

    def __init__(self, features_size, low, high, state_dependent_std=False, min_std=0.1):
        super().__init__()
        low = torch.as_tensor(np.asarray(low, np.float32).reshape(-1))
        high = torch.as_tensor(np.asarray(high, np.float32).reshape(-1))
        self.action_size = self.mask_size = low.numel()
        self.state_dependent_std = state_dependent_std
        self.min_std = min_std
        n_outputs = 2 * self.action_size if state_dependent_std else self.action_size
        self.linear = nn.Linear(features_size, n_outputs)
        if not state_dependent_std:
            self.log_std = nn.Parameter(torch.zeros(1, self.action_size))
        self.register_buffer("scale", (high - low) / 2.0)
        self.register_buffer("offset", (high + low) / 2.0)

    def _dist(self, features):
        if self.state_dependent_std:
            mu, raw_std = torch.chunk(self.linear(features), 2, dim=-1)
            mu = 5 * torch.tanh(mu / 5)
            return torch.distributions.Normal(mu, F.softplus(raw_std) + self.min_std)
        mu = self.linear(features)
        return torch.distributions.Normal(mu, F.softplus(self.log_std))

    def _sample(self, dist, explore):
        """Gaussian sample x (the mean if not explore) and its tanh y."""
        x = dist.rsample() if explore else dist.mean
        return x, torch.tanh(x)

    def act(self, features, action_mask=None, explore=False):
        _, y = self._sample(self._dist(features), explore)
        return y * self.scale + self.offset

    def act_and_evaluate(self, features, action_mask=None, explore=False):
        dist = self._dist(features)
        x, y = self._sample(dist, explore)
        # Log prob with the tanh change of variables correction:
        log_prob = dist.log_prob(x) - torch.log(self.scale * (1 - y.pow(2)) + 1e-6)
        # The entropy is the Gaussian's, before the tanh (as evaluate):
        return (
            y * self.scale + self.offset,
            log_prob.sum(-1, keepdim=True),
            dist.entropy().sum(-1, keepdim=True),
        )

    def evaluate(self, features, action, action_mask=None):
        dist = self._dist(features)
        # Unsquash the action (kept inside (-1, 1) for atanh):
        y = ((action - self.offset) / self.scale).clamp(-1 + 1e-6, 1 - 1e-6)
        x = torch.atanh(y)
        log_prob = dist.log_prob(x) - torch.log(self.scale * (1 - y.pow(2)) + 1e-6)
        return log_prob.sum(-1, keepdim=True), dist.entropy().sum(-1, keepdim=True)


class DeterministicHead(ActionHead):
    """
    Box spaces: a deterministic action, tanh of the output layer scaled to
    [low, high] (DDPG and TD3; the agent adds the exploration noise).
    """

    def __init__(self, features_size, low, high):
        super().__init__()
        low = torch.as_tensor(np.asarray(low, np.float32).reshape(-1))
        high = torch.as_tensor(np.asarray(high, np.float32).reshape(-1))
        self.action_size = self.mask_size = low.numel()
        self.linear = nn.Linear(features_size, self.action_size)
        self.register_buffer("scale", (high - low) / 2.0)
        self.register_buffer("offset", (high + low) / 2.0)

    def act(self, features, action_mask=None, explore=False):
        return torch.tanh(self.linear(features)) * self.scale + self.offset

    def logits(self, features):
        """The values before the tanh."""
        return self.linear(features)


class RelaxedOneHotCategoricalHead(ActionHead):
    """
    Discrete (nvec=[n]) and MultiDiscrete (nvec) spaces: a Gumbel-Softmax per
    sub-space (DDPG, TD3 and SAC), with relaxed one-hot actions concatenated:
    samples when explore, else the probabilities. temperature is that of the
    Gumbel-Softmax (an attribute, which can be changed during training).
    evaluate gives the log probability of a relaxed action under the
    categorical (action . log_softmax) and the exact entropy of the
    categorical distributions, which is the entropy of the executed action
    argmax(action) at any temperature (Gumbel-max trick; SAC's entropy term,
    see reports/discrete_sac.md).
    """

    def __init__(self, features_size, nvec, temperature=1.0):
        super().__init__()
        self.nvec = _sizes(nvec)
        self.action_size = self.mask_size = sum(self.nvec)
        self.temperature = temperature
        self.linear = nn.Linear(features_size, self.action_size)

    def _logits(self, features, action_mask=None):
        logits = mask_logits(self.linear(features), action_mask)
        return torch.split(logits, self.nvec, dim=-1)

    def logits(self, features):
        """The logits of every sub-space, concatenated, before masking."""
        return self.linear(features)

    def _dists(self, features, action_mask=None):
        """The masked logits of each sub-space and their Gumbel-Softmax."""
        logits = self._logits(features, action_mask)
        dists = [SoftOneHotCategorical(self.temperature, logits=lg) for lg in logits]
        return logits, dists

    def _sample(self, logits_dists, explore):
        _, dists = logits_dists
        # rsample keeps the gradient through the sampled action:
        parts = [d.rsample() if explore else d.probs for d in dists]
        return torch.cat(parts, dim=-1)

    def _evaluate(self, logits_dists, action):
        logits, dists = logits_dists
        parts = torch.split(action, self.nvec, dim=-1)
        log_prob = _sum_parts([d.log_prob(a) for d, a in zip(dists, parts)])
        # Entropy of the categorical distributions:
        entropy = _sum_parts(
            [-(lg.softmax(-1) * lg.log_softmax(-1)).sum(-1) for lg in logits]
        )
        return log_prob, entropy

    def act(self, features, action_mask=None, explore=False):
        return self._sample(self._dists(features, action_mask), explore)

    def evaluate(self, features, action, action_mask=None):
        return self._evaluate(self._dists(features, action_mask), action)

    def act_and_evaluate(self, features, action_mask=None, explore=False):
        # One distribution for the action, its log probability and entropy:
        logits_dists = self._dists(features, action_mask)
        action = self._sample(logits_dists, explore)
        return (action, *self._evaluate(logits_dists, action))


class RelaxedBernoulliHead(ActionHead):
    """
    MultiBinary spaces: a RelaxedBernoulli per action (DDPG, TD3 and SAC),
    with probabilities in [0, 1]: [0.1, 0.9, 0.2, 0.0, 0.8, 1.0] (samples
    when explore, else the probabilities). temperature as in
    RelaxedOneHotCategoricalHead. The log probability of a relaxed action a
    is that of the Bernoulli with a as a soft label,
    a log(p) + (1 - a) log(1 - p), as RelaxedOneHotCategoricalHead's
    a . log(p) (the exact Bernoulli log probability for 0/1 actions; not the
    density of the relaxed distribution). The entropy is the exact entropy of
    the Bernoulli distributions, that of the executed action (a > 0.5) at
    any temperature (SAC's entropy term).
    """

    def __init__(self, features_size, n, temperature=1.0):
        super().__init__()
        self.action_size = self.mask_size = int(n)
        self.temperature = temperature
        self.linear = nn.Linear(features_size, self.action_size)

    def _dist(self, features, action_mask=None):
        logits = mask_logits(self.linear(features), action_mask)
        # A tensor temperature (its log_prob calls temperature.log()):
        temp = torch.as_tensor(
            self.temperature, dtype=logits.dtype, device=logits.device
        )
        return torch.distributions.RelaxedBernoulli(temp, logits=logits)

    def logits(self, features):
        """The logits, before masking."""
        return self.linear(features)

    def _sample(self, dist, explore):
        return dist.rsample() if explore else dist.probs

    def _evaluate(self, dist, action):
        # Bernoulli log probability with the relaxed action as a soft label
        # (dist.logits are the masked logits):
        log_prob = -F.binary_cross_entropy_with_logits(
            dist.logits, action, reduction="none"
        ).sum(-1, keepdim=True)
        entropy = torch.distributions.Bernoulli(logits=dist.logits).entropy()
        return log_prob, entropy.sum(-1, keepdim=True)

    def act(self, features, action_mask=None, explore=False):
        return self._sample(self._dist(features, action_mask), explore)

    def evaluate(self, features, action, action_mask=None):
        return self._evaluate(self._dist(features, action_mask), action)

    def act_and_evaluate(self, features, action_mask=None, explore=False):
        # One distribution for the action, its log probability and entropy:
        dist = self._dist(features, action_mask)
        action = self._sample(dist, explore)
        return (action, *self._evaluate(dist, action))


class TupleHead(ActionHead):
    """
    Tuple spaces: one head per part, sharing the features. Actions (and action
    masks) are the parts concatenated in order; log probabilities and
    entropies are summed over the parts.
    """

    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)
        self.action_sizes = [h.action_size for h in self.heads]
        self.mask_sizes = [h.mask_size for h in self.heads]
        self.action_size = sum(self.action_sizes)
        self.mask_size = sum(self.mask_sizes)

    def _split_masks(self, action_mask):
        if action_mask is None:
            return [None] * len(self.heads)
        action_mask = torch.as_tensor(action_mask)
        return torch.split(action_mask, self.mask_sizes, dim=-1)

    def act(self, features, action_mask=None, explore=False):
        masks = self._split_masks(action_mask)
        parts = [
            h.act(features, m, explore=explore)
            for h, m in zip(self.heads, masks)
        ]
        return torch.cat(parts, dim=-1)

    def evaluate(self, features, action, action_mask=None):
        masks = self._split_masks(action_mask)
        parts = torch.split(action, self.action_sizes, dim=-1)
        results = [
            h.evaluate(features, a, m)
            for h, a, m in zip(self.heads, parts, masks)
        ]
        log_prob = torch.cat([lp for lp, _ in results], dim=-1).sum(-1, keepdim=True)
        entropy = torch.cat([e for _, e in results], dim=-1).sum(-1, keepdim=True)
        return log_prob, entropy

    def act_and_evaluate(self, features, action_mask=None, explore=False):
        masks = self._split_masks(action_mask)
        results = [
            h.act_and_evaluate(features, m, explore=explore)
            for h, m in zip(self.heads, masks)
        ]
        action = torch.cat([a for a, _, _ in results], dim=-1)
        log_prob = torch.cat([lp for _, lp, _ in results], dim=-1).sum(-1, keepdim=True)
        entropy = torch.cat([e for _, _, e in results], dim=-1).sum(-1, keepdim=True)
        return action, log_prob, entropy


def make_squashed_head(action_space, features_size, algo_name="SAC"):
    """
    Default head of SAC: relaxed one-hot categorical (Discrete, MultiDiscrete),
    relaxed Bernoulli (MultiBinary) and squashed Gaussian (Box).
    """
    space_type = get_space_type(action_space)
    if space_type == "Discrete":
        return RelaxedOneHotCategoricalHead(features_size, [action_space.n])
    if space_type == "MultiDiscrete":
        return RelaxedOneHotCategoricalHead(features_size, action_space.nvec)
    if space_type == "MultiBinary":
        return RelaxedBernoulliHead(features_size, get_flat_dim(action_space))
    if space_type == "Box":
        return SquashedGaussianHead(features_size, action_space.low, action_space.high)
    raise NotImplementedError(
        f"{space_type} action spaces are not supported by {algo_name}."
    )
