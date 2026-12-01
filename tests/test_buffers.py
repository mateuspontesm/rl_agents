"""
Exact checks of what the buffers store and sample, against hand-computed
references. Fast (no networks, no training).

Run with `python tests/test_buffers.py` or `pytest tests/test_buffers.py`.

Flags follow the runners: done = terminal or truncated (episode ended),
terminal = the task really ended (no bootstrap).
"""

import itertools

import gymnasium
import numpy as np
import torch

from rl_agents.buffers.buffer import OnPolicyBuffer
from rl_agents.buffers.prioritized_replay import PrioritizedReplayWrapper
from rl_agents.buffers.rec_buffer import RecOnPolicyBuffer
from rl_agents.buffers.rec_replay_buffer import RecReplayBuffer
from rl_agents.buffers.replay_buffer import ReplayBuffer
from rl_agents.buffers.sequence_buffer import SequenceReplayBuffer
from rl_agents.common.env_spec import EnvSpec
from rl_agents.common.transitions import BATCH_FIELDS, Batch
from rl_agents.common.utils import (
    action_to_env,
    get_one_hot_offsets,
    format_obs,
    get_obs_dtype,
    get_obs_shape,
)

GAMMA = 0.9
OBS_SPACE = gymnasium.spaces.Box(-1e6, 1e6, (2,))
ACT_SPACE = gymnasium.spaces.Box(-1, 1, (1,))

# Episode flags per env over 10 steps: (terminal, truncated)
FLAGS = [
    (
        np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], bool),
        np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0], bool),
    ),
    (
        np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0], bool),
        np.array([0, 1, 0, 0, 0, 0, 0, 0, 1, 0], bool),
    ),
]
T = 10


class Env:
    observation_space = OBS_SPACE
    action_space = ACT_SPACE


class VecEnv:
    num_envs = 2
    single_observation_space = OBS_SPACE
    single_action_space = ACT_SPACE


def make_spec(n_envs):
    return EnvSpec(OBS_SPACE, ACT_SPACE, num_envs=2 if n_envs == 2 else None)


def to_np(t):
    return t.detach().cpu().numpy()


def squeeze_env(n_envs):
    """Single envs push scalars / [dim] arrays, vector envs [n_envs, ...]."""
    return (lambda x: x[0]) if n_envs == 1 else (lambda x: x)


def rollout(n_envs, seed=0):
    """Rewards, values and next values per step and env, plus the flags."""
    rng = np.random.default_rng(seed)
    data = {
        "reward": rng.uniform(0, 2, (T, n_envs)),
        "value": rng.uniform(0, 5, (T, n_envs)),
        "next_value": rng.uniform(0, 5, (T, n_envs)),
        "terminal": np.stack([FLAGS[e][0] for e in range(n_envs)], 1),
        "truncated": np.stack([FLAGS[e][1] for e in range(n_envs)], 1),
    }
    data["done"] = data["terminal"] | data["truncated"]
    return data


# ##################################################################### #
#                          On-policy buffers                            #
# ##################################################################### #


def reference_returns(d, e, gae_lmb=None):
    """Returns for env e: MC, or GAE + values when gae_lmb is given."""
    r, v, nv = d["reward"][:, e], d["value"][:, e], d["next_value"][:, e]
    term, done = d["terminal"][:, e], d["done"][:, e].copy()
    done[-1] = True  # the last stored step ends its episode
    if gae_lmb is None:
        g = np.zeros(T)
        for t in reversed(range(T)):
            if done[t]:
                g[t] = r[t] + (0.0 if term[t] else GAMMA * nv[t])
            else:
                g[t] = r[t] + GAMMA * g[t + 1]
        return g
    adv = np.zeros(T)
    for t in reversed(range(T)):
        delta = r[t] + GAMMA * (1 - term[t]) * nv[t] - v[t]
        adv[t] = delta + (0.0 if done[t] else GAMMA * gae_lmb * adv[t + 1])
    return adv + v


def fill_on_policy(buffer, d, n_envs, hidden=None):
    sq = squeeze_env(n_envs)
    for t in range(T):
        obs = np.stack([[t, e] for e in range(n_envs)]).astype(np.float32)
        kwargs = {} if hidden is None else hidden(t)
        buffer.push(
            observation=sq(obs),
            action=sq(np.zeros((n_envs, 1), np.float32)),
            reward=sq(d["reward"][t]),
            next_observation=sq(obs + 1),
            done=sq(d["done"][t]),
            value=sq(d["value"][t]),
            next_value=sq(d["next_value"][t]),
            terminal=sq(d["terminal"][t]),
            **kwargs,
        )


def test_on_policy_returns():
    """OnPolicyBuffer: MC and GAE returns with terminations and truncations."""
    for n_envs, gae in itertools.product([1, 2], [False, True]):
        d = rollout(n_envs)
        buffer = OnPolicyBuffer(make_spec(n_envs), gamma=GAMMA, gae=gae, gae_lmb=0.8)
        fill_on_policy(buffer, d, n_envs)
        batch = buffer.sample()
        # Batch is env by env: [env0 steps..., env1 steps...]
        returns = to_np(batch.returns).reshape(n_envs, T)
        advantages = to_np(batch.advantages).reshape(n_envs, T)
        values = to_np(batch.values).reshape(n_envs, T)
        for e in range(n_envs):
            expected = reference_returns(d, e, 0.8 if gae else None)
            assert np.allclose(returns[e], expected, atol=1e-5), (n_envs, gae, e)
            assert np.allclose(advantages[e], expected - values[e], atol=1e-5)


def test_rec_on_policy_returns_and_hidden():
    """
    RecOnPolicyBuffer: returns, sequences and their initial hidden states, in
    the structure they were pushed with (a tensor for GRU, [hx, cx] for LSTM).
    """
    H = 4
    for n_envs, rec_type, seq_len, shuffle in itertools.product(
        [1, 2], ["gru", "lstm"], [-1, 3], [False, True]
    ):
        d = rollout(n_envs)

        def hidden(t):
            # Hidden state [1, n_envs, H] encoding (step, env):
            h = np.zeros((1, n_envs, H), np.float32)
            for e in range(n_envs):
                h[0, e] = 100 * t + e
            h = torch.tensor(h)
            hc = torch.tensor(-to_np(h))
            if rec_type == "lstm":
                return {"hidden_actor": [h, h + 0.5], "hidden_critic": [hc, hc]}
            return {"hidden_actor": h, "hidden_critic": hc}

        buffer = RecOnPolicyBuffer(
            make_spec(n_envs),
            gamma=GAMMA,
            sequence_length=seq_len,
            shuffle=shuffle,
        )
        fill_on_policy(buffer, d, n_envs, hidden)
        batch = buffer.sample()
        case = (n_envs, rec_type, seq_len, shuffle)

        obs = to_np(batch.observations)  # [batch, seq_len, 2] = (step, env)
        masks = to_np(batch.traj_masks)[..., 0]
        returns = to_np(batch.returns)[..., 0]
        h_actor = batch.h_actor[0] if rec_type == "lstm" else batch.h_actor
        h_critic = batch.h_critic[0] if rec_type == "lstm" else batch.h_critic
        h_actor, h_critic = to_np(h_actor), to_np(h_critic)
        assert h_actor.shape == (1, len(obs), H), case

        expected_returns = [reference_returns(d, e) for e in range(n_envs)]
        n_steps = 0
        for b in range(len(obs)):
            real = masks[b] == 1
            steps = obs[b, real, 0].astype(int)
            env = int(obs[b, 0, 1])
            n_steps += len(steps)
            # Consecutive steps of one env, inside one episode:
            assert np.all(obs[b, real, 1] == env), case
            assert np.all(np.diff(steps) == 1), case
            assert not np.any(d["done"][steps[:-1], env]), case
            if seq_len > 0:
                assert len(steps) <= seq_len, case
            # Returns of each step:
            assert np.allclose(
                returns[b, real], expected_returns[env][steps], atol=1e-5
            ), case
            # Initial hidden state = the one pushed with the first step:
            assert np.all(h_actor[0, b] == 100 * steps[0] + env), case
            assert np.all(h_critic[0, b] == -(100 * steps[0] + env)), case
            if rec_type == "lstm":
                assert np.all(to_np(batch.h_actor[1])[0, b] == h_actor[0, b] + 0.5)
        assert n_steps == T * n_envs, case


def test_rec_on_policy_one_hot_vector_env():
    """
    RecOnPolicyBuffer: one-hot actions round-trip with vector envs, and padded
    steps hold a valid one-hot action (the first of each sub-space).
    """
    for space, n_envs in itertools.product(
        [gymnasium.spaces.Discrete(4), gymnasium.spaces.MultiDiscrete([3, 4])], [1, 2]
    ):
        nvec = [space.n] if isinstance(space, gymnasium.spaces.Discrete) else space.nvec

        class OneHotVecEnv:
            # Like gymnasium vector envs: action_space is the batched space.
            num_envs = n_envs
            single_observation_space = OBS_SPACE
            single_action_space = space
            action_space = gymnasium.vector.utils.batch_space(space, n_envs)

        env = (
            OneHotVecEnv()
            if n_envs > 1
            else type(
                "OneHotEnv", (), {"observation_space": OBS_SPACE, "action_space": space}
            )()
        )
        buffer = RecOnPolicyBuffer(EnvSpec.from_env(env), sequence_length=3)
        d = rollout(n_envs)
        sq = squeeze_env(n_envs)
        pushed = {}
        for t in range(T):
            actions = []
            for e in range(n_envs):
                idx = [(t + e + k) % n for k, n in enumerate(nvec)]
                actions.append(
                    np.concatenate([np.eye(n)[i] for n, i in zip(nvec, idx)])
                )
                pushed[(t, e)] = actions[-1]
            obs = np.array([[t, e] for e in range(n_envs)], np.float32)
            buffer.push(
                observation=sq(obs),
                action=sq(np.stack(actions)),
                reward=sq(d["reward"][t]),
                next_observation=sq(obs),
                done=sq(d["done"][t]),
                value=sq(d["value"][t]),
                next_value=sq(d["next_value"][t]),
                terminal=sq(d["terminal"][t]),
            )
        batch = buffer.sample()
        obs, actions = to_np(batch.observations), to_np(batch.actions)
        masks = to_np(batch.traj_masks)[..., 0]
        assert actions.shape[-1] == sum(nvec), (space, n_envs)
        for b, s in zip(*np.nonzero(masks)):
            key = (int(obs[b, s, 0]), int(obs[b, s, 1]))
            assert np.array_equal(actions[b, s], pushed[key]), (space, n_envs, key)
        first = np.concatenate([np.eye(n)[0] for n in nvec])
        assert (masks == 0).any(), (space, n_envs)
        for b, s in zip(*np.nonzero(masks == 0)):
            assert np.array_equal(actions[b, s], first), (space, n_envs, b, s)


# ##################################################################### #
#                          Off-policy buffers                           #
# ##################################################################### #

NEXT_OBS = np.random.default_rng(1).uniform(0, 5, (T, 2))


def reference_n_step(d, e, k, n_step):
    """(reward, next_obs code, gamma, terminal) of the n-step transition at k."""
    reward = 0.0
    for j in range(n_step):
        s = k + j
        reward += GAMMA**j * d["reward"][s, e]
        if d["done"][s, e] or j == n_step - 1:
            return reward, NEXT_OBS[s, e], GAMMA ** (j + 1), d["terminal"][s, e]


def fill_off_policy(buffer, d, n_envs, hidden=None):
    sq = squeeze_env(n_envs)
    written = []
    for t in range(T):
        obs = np.stack([[t, e] for e in range(n_envs)]).astype(np.float32)
        next_obs = np.stack([[NEXT_OBS[t, e], e] for e in range(n_envs)])
        kwargs = {} if hidden is None else hidden(t)
        idxs = buffer.push(
            observation=sq(obs),
            action=sq(np.zeros((n_envs, 1), np.float32)),
            reward=sq(d["reward"][t]),
            next_observation=sq(next_obs.astype(np.float32)),
            done=sq(d["done"][t]),
            terminal=sq(d["terminal"][t]),
            **kwargs,
        )
        if idxs:
            written.extend(idxs)
    return written


def check_n_step_rows(batch, d, n_step, case):
    """Every sampled row against reference_n_step, row by row."""
    obs = to_np(batch.observations).reshape(-1, 2)
    fields = [
        to_np(x).reshape(-1)
        for x in (batch.rewards, batch.next_observations[..., 0], batch.gammas)
    ]
    terminals = to_np(batch.terminals).reshape(-1)
    masks = to_np(batch.traj_masks).reshape(-1)
    for i in np.flatnonzero(masks):
        k, e = int(obs[i, 0]), int(obs[i, 1])
        reward, next_obs, gamma, terminal = reference_n_step(d, e, k, n_step)
        assert np.isclose(fields[0][i], reward, atol=1e-5), (case, k, e)
        assert np.isclose(fields[1][i], next_obs, atol=1e-5), (case, k, e)
        assert np.isclose(fields[2][i], gamma, atol=1e-6), (case, k, e)
        assert terminals[i] == terminal, (case, k, e)


def test_replay_n_step():
    """ReplayBuffer: n-step rewards, next observations, gammas and terminals."""
    for n_envs, n_step in itertools.product([1, 2], [1, 3]):
        d = rollout(n_envs)
        buffer = ReplayBuffer(
            make_spec(n_envs), capacity=100, n_step=n_step, gamma=GAMMA
        )
        written = fill_off_policy(buffer, d, n_envs)
        # The last n_step - 1 steps of each env are still in the n-step handler:
        assert len(buffer) == (T - n_step + 1) * n_envs == len(written)
        check_n_step_rows(buffer.sample_from_idxs(written), d, n_step, (n_envs, n_step))


def test_replay_episode_step():
    """
    ReplayBuffer stores the optional episode step t: sampled as batch.t, the
    t of the first step for n-step transitions; None without t; t given on
    some pushes only raises.
    """
    for n_envs, n_step in itertools.product([1, 2], [1, 3]):
        sq = squeeze_env(n_envs)
        d = rollout(n_envs)
        buffer = ReplayBuffer(make_spec(n_envs), capacity=100, n_step=n_step)
        # t = 10 * step + env, so it can be checked against the observation
        # code (step, env):
        codes = lambda step: {"t": sq(10.0 * step + np.arange(n_envs))}
        written = fill_off_policy(buffer, d, n_envs, hidden=codes)
        batch = buffer.sample_from_idxs(written)
        obs = to_np(batch.observations).reshape(-1, 2)
        t = to_np(batch.t).reshape(-1)
        assert np.allclose(t, 10 * obs[:, 0] + obs[:, 1]), (n_envs, n_step)

    buffer = ReplayBuffer(make_spec(1), capacity=100)
    fill_off_policy(buffer, rollout(1), 1)
    assert buffer.sample(4).t is None
    # t on every push, or never:
    for first, second in [(None, 3), (3, None)]:
        buffer = ReplayBuffer(make_spec(1), capacity=100)
        push = lambda t: buffer.push(
            np.zeros(2), np.zeros(1), 0.0, np.zeros(2), False, t=t
        )
        push(first)
        try:
            push(second)
        except ValueError as error:
            assert "never" in str(error), str(error)
        else:
            raise AssertionError(f"no error for t={first} then t={second}")


def test_replay_demos_and_wrap():
    """ReplayBuffer: demos stay at the start, online rows wrap around them."""
    n_demos, capacity = 3, 9
    demos = [
        (
            np.full(2, 1000 + i, np.float32),
            np.zeros(1),
            1.0,
            np.zeros(2),
            False,
            None,
            0,
        )
        for i in range(n_demos)
    ]
    for n_envs in [1, 2]:
        buffer = ReplayBuffer(make_spec(n_envs), capacity=capacity, demos=demos)
        assert buffer.n_demos == n_demos and len(buffer) == n_demos
        d = rollout(n_envs)
        written = fill_off_policy(buffer, d, n_envs) + fill_off_policy(
            buffer, d, n_envs
        )
        assert len(buffer) == capacity
        assert all(n_demos <= i < capacity for i in written), written
        obs = to_np(buffer.sample_from_idxs(list(range(n_demos))).observations)
        assert np.all(obs[:, 0] == 1000 + np.arange(n_demos))


def test_prioritized_replay():
    """PER: new rows get priorities, samples stay in range, updates are used."""
    for n_envs in [1, 2]:
        buffer = ReplayBuffer(make_spec(n_envs), capacity=8, n_step=1, gamma=GAMMA)
        per = PrioritizedReplayWrapper(buffer, alpha=1.0)
        d = rollout(n_envs)
        for _ in range(3):  # wraps around the buffer
            written = fill_off_policy(per, d, n_envs)
            assert written
            for i in written:
                assert per.sum_tree[i] > 0
        assert np.isclose(per.sum_tree.sum(0, len(buffer)), len(buffer))
        batch, idxs, _ = per.sample(4)
        assert all(0 <= i < len(buffer) for i in idxs)
        weights = to_np(batch.weights)
        assert np.all(weights > 0) and np.all(weights <= 1 + 1e-6)
        # A row with a much larger priority dominates the samples:
        per.update_priorities(
            list(range(len(buffer))), [1e-3] * (len(buffer) - 1) + [1e3]
        )
        _, idxs, _ = per.sample(8)
        assert sum(i == len(buffer) - 1 for i in idxs) >= 6, idxs


def test_rec_replay():
    """RecReplayBuffer: windows of one episode, n-step targets, initial hidden."""
    H = 4
    for n_envs, n_step, seq_len, rec_type in itertools.product(
        [1, 2], [1, 3], [3, -1], ["gru", "lstm"]
    ):
        d = rollout(n_envs)

        def hidden(t):
            h = np.zeros((1, n_envs, H), np.float32)
            for e in range(n_envs):
                h[0, e] = 100 * t + e
            h = torch.tensor(h)
            return {"hidden_actor": [h, h + 0.5] if rec_type == "lstm" else h}

        buffer = RecReplayBuffer(
            make_spec(n_envs),
            capacity=100,
            sequence_length=seq_len,
            n_step=n_step,
            gamma=GAMMA,
        )
        fill_off_policy(buffer, d, n_envs, hidden)
        case = (n_envs, n_step, seq_len, rec_type)

        if seq_len > 0:
            starts = list(range(len(buffer)))
        else:
            # Whole episodes start at the first step of an episode:
            starts = list(np.flatnonzero(buffer.ep_steps[: len(buffer)] == 0))
        batch = buffer.sample_from_idxs(starts)
        check_n_step_rows(batch, d, n_step, case)

        obs = to_np(batch.observations)
        masks = to_np(batch.traj_masks)[..., 0]
        h_actor = batch.h_actor[0] if rec_type == "lstm" else batch.h_actor
        h_actor = to_np(h_actor)
        assert h_actor.shape == (1, len(starts), H), case
        for b in range(len(starts)):
            real = masks[b] == 1
            steps = obs[b, real, 0].astype(int)
            env = int(obs[b, 0, 1])
            assert np.all(obs[b, real, 1] == env), case
            assert np.all(np.diff(steps) == 1), case
            assert not np.any(d["done"][steps[:-1], env]), case
            if seq_len > 0:
                assert len(steps) <= seq_len, case
            assert np.all(h_actor[0, b] == 100 * steps[0] + env), case

        # Without pushed hidden states the batch has none:
        plain = RecReplayBuffer(
            make_spec(n_envs), capacity=100, sequence_length=seq_len
        )
        fill_off_policy(plain, d, n_envs)
        batch = plain.sample(2)
        assert batch.h_actor is None and batch.h_critic is None


def test_env_spec():
    """
    EnvSpec from an env (single or vector) or by hand; every buffer built from
    it samples a Batch.
    """
    assert EnvSpec.from_env(Env()) == EnvSpec(OBS_SPACE, ACT_SPACE)
    assert EnvSpec.from_env(VecEnv()) == EnvSpec(OBS_SPACE, ACT_SPACE, num_envs=2)
    try:
        EnvSpec(OBS_SPACE, ACT_SPACE, num_envs=0)
    except ValueError as error:
        assert "num_envs" in str(error)
    else:
        raise AssertionError("no error for num_envs=0")
    buffers = [
        (OnPolicyBuffer, fill_on_policy, {}),
        (RecOnPolicyBuffer, fill_on_policy, {"sequence_length": 3}),
        (ReplayBuffer, fill_off_policy, {"n_step": 3}),
        (RecReplayBuffer, fill_off_policy, {"n_step": 3}),
    ]
    for n_envs, env in [(1, Env()), (2, VecEnv())]:
        d = rollout(n_envs)
        for cls, fill, kwargs in buffers:
            buffer = cls(EnvSpec.from_env(env), **kwargs)
            fill(buffer, d, n_envs)
            if fill is fill_on_policy:
                batch = buffer.sample()
            else:
                batch = buffer.sample_from_idxs(list(range(len(buffer))))
            assert isinstance(batch, Batch), cls.__name__
            assert set(BATCH_FIELDS) == {f for f in vars(batch)}, cls.__name__


def test_non_flat_observations():
    """All buffers keep the shape of the observations, env by env."""
    shape = (2, 3)
    obs_space = gymnasium.spaces.Box(-1e6, 1e6, shape)
    for n_envs in [1, 2]:
        spec = EnvSpec(obs_space, ACT_SPACE, num_envs=n_envs if n_envs > 1 else None)
        sq = squeeze_env(n_envs)
        d = rollout(n_envs)
        for cls in [OnPolicyBuffer, RecOnPolicyBuffer, ReplayBuffer, RecReplayBuffer]:
            buffer = cls(spec)
            for t in range(T):
                # Observation codes (step, env) in the first two entries:
                obs = np.zeros((n_envs,) + shape, np.float32)
                obs[:, 0, 0] = t
                obs[:, 0, 1] = np.arange(n_envs)
                kwargs = {"value": sq(d["value"][t]), "next_value": sq(d["value"][t])}
                buffer.push(
                    observation=sq(obs),
                    action=sq(np.zeros((n_envs, 1), np.float32)),
                    reward=sq(d["reward"][t]),
                    next_observation=sq(obs),
                    done=sq(d["done"][t]),
                    terminal=sq(d["terminal"][t]),
                    **kwargs,
                )
            if cls in (OnPolicyBuffer, RecOnPolicyBuffer):
                batch = buffer.sample()
            else:
                batch = buffer.sample_from_idxs(list(range(len(buffer))))
            obs = to_np(batch.observations)
            # [batch, (seq_len,) *shape]:
            assert obs.shape[-2:] == shape, (cls.__name__, n_envs, obs.shape)
            masks = to_np(batch.traj_masks).reshape(obs.shape[:-2]) == 1
            rows = obs[masks]
            assert set(map(tuple, rows[:, 0, :2].astype(int))) == {
                (t, e) for t in range(T) for e in range(n_envs)
            }, (cls.__name__, n_envs)
            assert np.all(rows[:, 0, 2:] == 0) and np.all(rows[:, 1:] == 0)


def test_uint8_observations():
    """
    Integer observations (uint8 images, Discrete indices) are stored in their
    dtype and sampled as the same values in float; float observations are
    stored as float32.
    """
    image = gymnasium.spaces.Box(0, 255, (2, 3), np.uint8)
    assert get_obs_dtype(image) == np.uint8
    assert get_obs_dtype(gymnasium.spaces.Box(-1, 1, (2,), np.float64)) == np.float32
    assert get_obs_dtype(gymnasium.spaces.Discrete(3)) == np.int64
    spec = EnvSpec(image, ACT_SPACE)
    d = rollout(1)
    sq = squeeze_env(1)
    for cls in [OnPolicyBuffer, RecOnPolicyBuffer, ReplayBuffer, RecReplayBuffer]:
        buffer = cls(spec)
        pushed = []
        for t in range(T):
            obs = np.full((2, 3), 250 + t % 6, np.uint8)
            pushed.append(obs)
            buffer.push(
                observation=obs,
                action=np.zeros(1, np.float32),
                reward=sq(d["reward"][t]),
                next_observation=obs,
                done=sq(d["done"][t]),
                terminal=sq(d["terminal"][t]),
                value=sq(d["value"][t]),
                next_value=sq(d["value"][t]),
            )
        if cls is OnPolicyBuffer:
            stored = np.stack(buffer._buffer["observations"])
            batch = buffer.sample()
        else:
            key = "observations" if cls is RecOnPolicyBuffer else "observation"
            stored = buffer._buffer[key]
            batch = (
                buffer.sample()
                if cls is RecOnPolicyBuffer
                else buffer.sample_from_idxs(list(range(len(buffer))))
            )
        assert stored.dtype == np.uint8, (cls.__name__, stored.dtype)
        obs = to_np(batch.observations)
        masks = to_np(batch.traj_masks).reshape(obs.shape[:-2]) == 1
        values = set(obs[masks][:, 0, 0].tolist())
        assert values == {float(250 + t % 6) for t in range(T)}, (cls.__name__, values)


def test_format_obs():
    """
    Observations are taken as they are: only the batch dimension is added,
    the shape and values are kept (Discrete as its index, not one-hot), for a
    single observation and for a batch. Spaces without a shape raise.
    """
    spaces = gymnasium.spaces
    cases = [
        (spaces.Box(0, 255, (2, 4, 4), np.uint8), (2, 4, 4)),
        (spaces.Box(-1, 1, (3,)), (3,)),
        (spaces.Discrete(4), (1,)),
        (spaces.MultiDiscrete([2, 3]), (2,)),
        (spaces.MultiBinary(3), (3,)),
    ]
    for space, shape in cases:
        assert get_obs_shape(space) == shape, space
        sample = space.sample()
        single = format_obs(sample, space)
        assert single.shape == (1, *shape), space
        assert np.array_equal(single.reshape(-1), np.reshape(sample, -1)), space
        batch = np.stack([space.sample() for _ in range(3)])
        formatted = format_obs(batch, space)
        assert formatted.shape == (3, *shape), space
        assert np.array_equal(formatted.reshape(3, -1), batch.reshape(3, -1)), space

    for space in [
        spaces.Tuple((spaces.Box(-1, 1, (2,)), spaces.Discrete(3))),
        spaces.Dict({"id": spaces.Discrete(2)}),
    ]:
        try:
            get_obs_shape(space)
        except NotImplementedError:
            continue
        raise AssertionError(f"no error for {space}")

    # Observations that do not match the space's shape raise:
    try:
        format_obs(np.zeros(5), spaces.Box(-1, 1, (2,)))
    except ValueError as error:
        assert "does not match the network input" in str(error)
    else:
        raise AssertionError("no error for a mismatched observation")

    # Buffers store them as they are (the Discrete index):
    buffer = ReplayBuffer(EnvSpec(spaces.Discrete(4), ACT_SPACE))
    buffer.push(2, np.zeros(1), 1.0, 3, False)
    batch = buffer.sample_from_idxs([0])
    assert np.array_equal(to_np(batch.observations), [[2]])
    assert np.array_equal(to_np(batch.next_observations), [[3]])


def test_action_to_env():
    """
    Actions in the agents' format (flat, one-hot Discrete and MultiDiscrete
    parts) are converted to the env's format, for a single env and a vector
    env, and the results are in the space.
    """
    spaces = gymnasium.spaces
    discrete = spaces.Discrete(4)
    assert action_to_env(np.array([0, 0, 1, 0.0]), discrete) == 2
    assert isinstance(action_to_env(np.array([0, 0, 1, 0.0]), discrete), int)
    # Relaxed one-hots (DDPG/TD3) take the argmax, and Discrete start is kept:
    assert action_to_env(np.array([0.1, 0.7, 0.2]), spaces.Discrete(3, start=5)) == 6
    vector = action_to_env(np.array([[1, 0, 0, 0.0], [0, 0, 0, 1.0]]), discrete)
    assert np.array_equal(vector, [0, 3]), vector

    multi = spaces.MultiDiscrete([2, 3])
    single = action_to_env(np.array([0, 1, 0, 0, 1.0]), multi)
    assert np.array_equal(single, [1, 2]) and multi.contains(single), single
    vector = action_to_env(np.array([[1, 0, 1, 0, 0.0], [0, 1, 0, 1, 0.0]]), multi)
    assert np.array_equal(vector, [[0, 0], [1, 1]]), vector

    binary = spaces.MultiBinary(3)
    single = action_to_env(np.array([0.2, 0.5, 0.9]), binary)
    assert np.array_equal(single, [0, 1, 1]) and binary.contains(single), single

    box = spaces.Box(-1, 1, (2,))
    single = action_to_env(np.array([-3.0, 0.5]), box)
    assert np.allclose(single, [-1, 0.5]) and box.contains(single), single
    vector = action_to_env(np.array([[2.0, 0.0], [0.0, -2.0]]), box)
    assert np.allclose(vector, [[1, 0], [0, -1]]), vector
    # Clipping an already clipped action changes nothing (e.g. ClipAction):
    assert np.array_equal(action_to_env(single, box), single)

    hybrid = spaces.Tuple((spaces.Discrete(3), spaces.Box(-1, 1, (2,))))
    single = action_to_env(np.array([0, 0, 1, 0.3, 4.0]), hybrid)
    assert single[0] == 2 and np.allclose(single[1], [0.3, 1.0]), single
    assert hybrid.contains(single), single
    vector = action_to_env(np.array([[1, 0, 0, 0.3, 0.0], [0, 1, 0, -5, 0.0]]), hybrid)
    assert np.array_equal(vector[0], [0, 1]), vector
    assert np.allclose(vector[1], [[0.3, 0.0], [-1.0, 0.0]]), vector

    # Start of each one-hot part in the flat vector (for the padding):
    assert get_one_hot_offsets(discrete) == [0]
    assert get_one_hot_offsets(multi) == [0, 2]
    assert get_one_hot_offsets(box) == [] and get_one_hot_offsets(binary) == []
    nested = spaces.Tuple((box, multi, spaces.Discrete(2)))
    assert get_one_hot_offsets(nested) == [2, 4, 7]


def sequence_buffer_with_episodes(capacity, lengths, terminal=True):
    """
    A SequenceReplayBuffer filled with episodes of the given lengths (steps):
    observation k (in add order) is [k, k], the action that led to it the
    one-hot of k % 3, its reward k; each episode ends terminal or truncated.
    """
    spec = EnvSpec(OBS_SPACE, gymnasium.spaces.Discrete(3))
    buffer = SequenceReplayBuffer(spec, capacity=capacity)
    k = 0
    for n_steps in lengths:
        buffer.add(np.full(2, k), is_first=True)
        k += 1
        for step in range(n_steps):
            last = step == n_steps - 1
            buffer.add(
                np.full(2, k),
                np.eye(3)[k % 3],
                float(k),
                is_terminal=terminal and last,
            )
            k += 1
    return buffer, k


def test_sequence_buffer():
    """
    Rows are (obs_t, a_{t-1}, r_{t-1}, is_first, is_terminal); chunks cross
    episodes with is_first where an episode starts and at the chunk start.
    """
    buffer, n_rows = sequence_buffer_with_episodes(capacity=20, lengths=[3, 2])
    assert len(buffer) == n_rows == 7
    batch = buffer.sample_from_starts([0, 2], length=5)
    assert batch.observations.shape == (2, 5, 2) and batch.actions.shape == (2, 5, 3)
    assert batch.observations.dtype == torch.float32
    # Chunk from row 0: episode 1 (rows 0-3), then episode 2 starts at row 4:
    assert np.allclose(batch.observations[0, :, 0], [0, 1, 2, 3, 4])
    assert np.allclose(batch.is_first[0, :, 0], [1, 0, 0, 0, 1])
    assert np.allclose(batch.is_terminal[0, :, 0], [0, 0, 0, 1, 0])
    # The first rows of episodes have no action and no reward:
    assert np.allclose(batch.actions[0, 0], 0) and np.allclose(batch.actions[0, 4], 0)
    assert np.allclose(batch.actions[0, 1], np.eye(3)[1])
    assert np.allclose(batch.rewards[0, :, 0], [0, 1, 2, 3, 0])
    # A chunk starting mid-episode has is_first at its start:
    assert np.allclose(batch.is_first[1, :, 0], [1, 0, 1, 0, 0])

    # Truncated episodes: no terminal, the next is_first ends them:
    buffer, _ = sequence_buffer_with_episodes(20, [2, 2], terminal=False)
    batch = buffer.sample_from_starts([0], length=6)
    assert np.allclose(batch.is_terminal, 0)
    assert np.allclose(batch.is_first[0, :, 0], [1, 0, 0, 1, 0, 0])

    # Integer observations are stored in their dtype, sampled as float:
    spec = EnvSpec(gymnasium.spaces.Box(0, 255, (3, 4, 4), np.uint8), ACT_SPACE)
    images = SequenceReplayBuffer(spec, capacity=5)
    images.add(np.full((3, 4, 4), 200, np.uint8), is_first=True)
    images.add(np.full((3, 4, 4), 7, np.uint8), np.array([0.5]), 1.0)
    assert images.observations.dtype == np.uint8
    batch = images.sample_from_starts([0], length=2)
    assert batch.observations.dtype == torch.float32
    assert np.allclose(batch.observations[0, 1], 7.0)
    assert np.allclose(batch.actions[0, 1], 0.5)


def test_sequence_buffer_write_pointer():
    """
    After wrapping around, sampled chunks are consecutive rows in add order:
    they never join the newest row to the oldest one.
    """
    np.random.seed(0)
    buffer, n_rows = sequence_buffer_with_episodes(capacity=10, lengths=[4, 5, 6])
    assert len(buffer) == 10 and n_rows == 18
    for _ in range(50):
        batch = buffer.sample(8, length=4)
        rows = batch.observations[..., 0].numpy()
        assert np.allclose(np.diff(rows, axis=1), 1), rows
        assert rows.min() >= n_rows - 10 and rows.max() <= n_rows - 1
    # The whole buffer is one valid chunk:
    batch = buffer.sample(1, length=10)
    assert np.allclose(batch.observations[0, :, 0], np.arange(8, 18))


def test_sequence_buffer_errors():
    spec = EnvSpec(OBS_SPACE, ACT_SPACE)
    buffer = SequenceReplayBuffer(spec, capacity=10)
    for call, message in [
        (lambda: buffer.add(np.zeros(2), np.zeros(1), 0.0), "is_first"),
        (lambda: buffer.add(np.zeros(2), np.zeros(1), is_first=True), "no action"),
        (lambda: buffer.sample(2, length=3), "at least 3"),
        (
            lambda: SequenceReplayBuffer(EnvSpec(OBS_SPACE, ACT_SPACE, num_envs=2)),
            "single env",
        ),
    ]:
        try:
            call()
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f"no error: {message}")
    buffer.add(np.zeros(2), is_first=True)
    try:
        buffer.add(np.zeros(2))
    except ValueError as error:
        assert "action" in str(error)
    else:
        raise AssertionError("no error for a row without action")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"All {len(tests)} buffer tests passed.")
