"""
Smoke tests for every agent: a short training loop on a dummy environment for
each action space, feedforward and recurrent, single env and 2 envs. Checks
the action shapes, that the updates run and give finite losses, and that a
saved actor reloads to the same greedy actions.

It does not check learning (see test_runners.py).

Run with `python tests/test_agents.py` or `pytest tests/test_agents.py`.
"""

import itertools

import gymnasium
import numpy as np
import torch

from rl_agents.buffers.buffer import OnPolicyBuffer
from rl_agents.buffers.rec_buffer import RecOnPolicyBuffer
from rl_agents.buffers.rec_replay_buffer import RecReplayBuffer
from rl_agents.buffers.replay_buffer import ReplayBuffer
from rl_agents.common.checks import AgentCheckError, check_agent
from rl_agents.common.env_spec import EnvSpec
from rl_agents.common.noises import NormalNoise, OUNoise
from rl_agents.common.utils import get_action_dim, get_obs_shape, perturb_action
from rl_agents.models.actors import Actor
from rl_agents.models.base import BaseMLPNet, BaseRecNet, FlatEncoder, NatureCNN
from rl_agents.models.heads import (
    BernoulliHead,
    CategoricalHead,
    DeterministicHead,
    GaussianHead,
    OneHotCategoricalHead,
    RelaxedBernoulliHead,
    RelaxedOneHotCategoricalHead,
    SquashedGaussianHead,
    StraightThroughOneHotHead,
    TruncatedGaussianHead,
    TupleHead,
)
from rl_agents.single_agent.a2c import A2C
from rl_agents.single_agent.base_agent import load_actor
from rl_agents.single_agent.ddpg import DDPG
from rl_agents.single_agent.ppo import PPO
from rl_agents.single_agent.sac import SAC
from rl_agents.single_agent.td3 import DEVICE, TD3

WIDTH = 32
N_STEPS = 150
ON_POLICY = {"ppo": PPO, "a2c": A2C}
OFF_POLICY = {"ddpg": DDPG, "td3": TD3, "sac": SAC}
SPACES = {
    "Box": gymnasium.spaces.Box(-2, 2, (2,)),
    "Discrete": gymnasium.spaces.Discrete(4),
    "MultiDiscrete": gymnasium.spaces.MultiDiscrete([3, 4]),
    "MultiBinary": gymnasium.spaces.MultiBinary(3),
    "Tuple": gymnasium.spaces.Tuple(
        (gymnasium.spaces.Discrete(3), gymnasium.spaces.Box(-2, 2, (2,)))
    ),
}
# Action spaces of the off-policy agents (DDPG, TD3, SAC):
OFF_POLICY_SPACES = [name for name in SPACES if name != "Tuple"]


def nets(extractor=None, **common):
    """
    actor_kwargs and critic_kwargs of the default networks: WIDTH wide, with
    the extractor (if any) on both and the common arguments (rec, cnn, ...).
    """
    actor_kwargs = {"actor_width": WIDTH, **common}
    critic_kwargs = {"critic_width": WIDTH, **common}
    if extractor is not None:
        actor_kwargs["actor_extractor"] = extractor
        critic_kwargs["critic_extractor"] = extractor
    return {"actor_kwargs": actor_kwargs, "critic_kwargs": critic_kwargs}


def known_issue(algo, space, rec, n_envs):
    """Reason to skip a case that is known not to work yet, or None."""
    if algo in OFF_POLICY and space not in OFF_POLICY_SPACES:
        return "Tuple action spaces are supported by PPO and A2C only"
    return None


class DummyEnv(gymnasium.Env):
    """
    Random observations and rewards. Episodes terminate at random or are
    truncated at max_len, so both episode ends are exercised.
    """

    def __init__(
        self, action_space, max_len=12, obs_shape=(3,), observation_space=None
    ):
        if observation_space is None:
            observation_space = gymnasium.spaces.Box(-1, 1, obs_shape)
        self.observation_space = observation_space
        self.action_space = action_space
        self.max_len = max_len

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observation_space.sample(), {}

    def step(self, action):
        assert self.action_space.contains(action), (action, self.action_space)
        self.t += 1
        terminal = bool(self.np_random.random() < 0.08)
        truncated = self.t >= self.max_len and not terminal
        reward = float(self.np_random.standard_normal())
        return self.observation_space.sample(), reward, terminal, truncated, {}


class SmallCNN(torch.nn.Module):
    """
    Example custom extractor: a small CNN on [channels, height, width]
    observations, with the factory signature (observation_space, **kwargs).
    """

    def __init__(self, observation_space, output_size=16):
        super().__init__()
        channels = observation_space.shape[0]
        self.cnn = torch.nn.Sequential(
            torch.nn.Conv2d(channels, 8, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, *observation_space.shape)).shape[-1]
        self.linear = torch.nn.Sequential(
            torch.nn.Linear(n_flat, output_size), torch.nn.ReLU()
        )
        self.output_size = output_size

    def forward(self, obs):
        return self.linear(self.cnn(obs))


IMAGE_SHAPE = (2, 4, 4)


class FlattenToVector(torch.nn.Module):
    """
    Example extractor that flattens the observations, scaling uint8 images
    to [0, 1] (the library does not normalize them).
    """

    def __init__(self, observation_space):
        super().__init__()
        self.output_size = int(np.prod(observation_space.shape))
        self.scale = 255.0 if observation_space.dtype == np.uint8 else 1.0

    def forward(self, obs):
        return obs.flatten(1) / self.scale


def reset_hidden(hidden, initial, done):
    """Initial hidden state for the envs whose episode ended."""
    if hidden is None:
        return None
    if isinstance(hidden, (list, tuple)):
        return [reset_hidden(h, h0, done) for h, h0 in zip(hidden, initial)]
    with torch.no_grad():
        mask = torch.as_tensor(np.asarray(done), dtype=torch.bool, device=hidden.device)
        hidden = hidden.clone()
        hidden[:, mask] = initial.detach()[:, mask]
    return hidden


def check_finite(info, case):
    for key, value in info.items():
        value = np.asarray(value, dtype=np.float64)
        assert np.all(np.isfinite(value)), (case, key, value)


def make_agent_and_buffer(
    algo, space, rec, n_envs, extractor=None, obs_shape=(3,), networks=None
):
    env = DummyEnv(SPACES[space], obs_shape=obs_shape)
    # Single env: from the env. Vector env: the env's spaces with num_envs:
    if n_envs == 1:
        spec = EnvSpec.from_env(env)
    else:
        spec = EnvSpec(env.observation_space, env.action_space, num_envs=n_envs)
    kwargs = nets(extractor, rec=rec)
    # Custom network classes and their kwargs (replacing the defaults'):
    kwargs.update(networks or {})
    # Sequence buffers when a network is recurrent (agent.rec):
    if algo in ON_POLICY:
        agent = ON_POLICY[algo](spec, **kwargs)
        if agent.rec:
            buffer = RecOnPolicyBuffer(spec, sequence_length=8)
        else:
            buffer = OnPolicyBuffer(spec)
    else:
        agent = OFF_POLICY[algo](spec, **kwargs)
        if agent.rec:
            buffer = RecReplayBuffer(spec, capacity=2000, sequence_length=4)
        else:
            buffer = ReplayBuffer(spec, capacity=2000)
    return agent, buffer, env


def run_case(
    algo, space, rec, n_envs, seed=0, extractor=None, obs_shape=(3,), networks=None
):
    case = (algo, space, f"rec={rec}", f"n_envs={n_envs}")
    torch.manual_seed(seed)
    on_policy = algo in ON_POLICY
    agent, buffer, spec = make_agent_and_buffer(
        algo, space, rec, n_envs, extractor, obs_shape, networks
    )
    envs = [DummyEnv(SPACES[space], obs_shape=obs_shape) for _ in range(n_envs)]
    # Actions are flat, with one-hot Discrete and MultiDiscrete parts:
    action_dim = get_action_dim(SPACES[space])
    single = (lambda x: x[0]) if n_envs == 1 else (lambda x: x)

    obs = np.stack([env.reset(seed=seed + i)[0] for i, env in enumerate(envs)])
    h_actor, h_critic = agent.reset(n_envs)
    n_updates = 0
    for step in range(N_STEPS):
        action, next_h_actor = agent.act(single(obs), hidden=h_actor)
        actions = np.reshape(action, (n_envs, -1))
        assert actions.shape == (n_envs, action_dim), (case, np.shape(action))

        # Step every env (in its own format), keeping the real next observation
        # for the buffer:
        env_actions = agent.transform_action_for_env(action)
        if n_envs == 1:
            env_actions = [env_actions]
        elif isinstance(env_actions, tuple):
            # Tuple spaces: one tuple of parts per env:
            env_actions = list(zip(*env_actions))
        next_obs, reward, terminal, truncated = [], [], [], []
        for env, a in zip(envs, env_actions):
            o, r, term, trunc, _ = env.step(a)
            next_obs.append(o)
            reward.append(r)
            terminal.append(term)
            truncated.append(trunc)
        next_obs = np.stack(next_obs)
        reward, terminal = np.array(reward), np.array(terminal)
        done = terminal | np.array(truncated)

        transition = {
            "observation": single(obs),
            "action": action,
            "reward": single(reward),
            "next_observation": single(next_obs),
            "done": single(done),
            "terminal": single(terminal),
            "hidden_actor": h_actor,
        }
        if on_policy:
            value, next_h_critic = agent.estimate_value(single(obs), hidden=h_critic)
            next_value, _ = agent.estimate_value(single(next_obs), hidden=next_h_critic)
            assert np.size(value) == n_envs, (case, np.shape(value))
            transition.update(
                value=value, next_value=next_value, hidden_critic=h_critic
            )
        buffer.push(**transition)

        # Train:
        if on_policy and len(buffer) >= 48:
            check_finite(agent.update(buffer.sample()), case)
            buffer.reset()
            n_updates += 1
        elif not on_policy and len(buffer) >= 32:
            check_finite(agent.update(buffer.sample(32)), case)
            n_updates += 1

        # Next step; envs whose episode ended start a new one (copy, as the
        # buffers may keep a reference to next_obs):
        obs = next_obs.copy()
        h_actor = next_h_actor
        h_critic = next_h_critic if on_policy else h_critic
        if done.any():
            initial = agent.reset(n_envs)
            for i in np.flatnonzero(done):
                obs[i] = envs[i].reset()[0]
            h_actor = reset_hidden(h_actor, initial[0], done)
            h_critic = reset_hidden(h_critic, initial[1], done)

    assert n_updates > 0, case

    # A saved actor reloads to the same greedy actions:
    clone, _, _ = make_agent_and_buffer(
        algo, space, rec, n_envs, extractor, obs_shape, networks
    )
    clone.load_actor_state(agent.get_model()["state_dict"])
    a1, _ = agent.act(single(obs), hidden=agent.reset(n_envs)[0], explore=False)
    a2, _ = clone.act(single(obs), hidden=clone.reset(n_envs)[0], explore=False)
    assert np.allclose(a1, a2, atol=1e-6), (case, a1, a2)


def cases(algos):
    for algo, space, rec, n_envs in itertools.product(
        algos, SPACES, [False, True], [1, 2]
    ):
        yield algo, space, rec, n_envs


def run_all(algos):
    skipped = []
    for args in cases(algos):
        reason = known_issue(*args)
        if reason:
            skipped.append((args, reason))
            continue
        run_case(*args)
    return skipped


def test_agents_from_spec():
    """
    An agent built from EnvSpec.from_env(env) and one built from an EnvSpec of
    the env's spaces are the same agent; with num_envs it takes and returns a
    leading [num_envs] dimension.
    """
    for algo, cls in {**ON_POLICY, **OFF_POLICY}.items():
        for name, space in SPACES.items():
            if algo not in ON_POLICY and name not in OFF_POLICY_SPACES:
                continue
            env = DummyEnv(space)
            sizes = nets()
            torch.manual_seed(0)
            from_env = cls(EnvSpec.from_env(env), **sizes)
            torch.manual_seed(0)
            from_spaces = cls(EnvSpec(env.observation_space, space), **sizes)
            assert from_env.spec == from_spaces.spec, (algo, name)
            for net in ["actor", "critic"]:
                a = getattr(from_env, net).state_dict()
                b = getattr(from_spaces, net).state_dict()
                assert a.keys() == b.keys(), (algo, name, net)
                assert all(torch.equal(a[k], b[k]) for k in a), (algo, name, net)
            obs = env.observation_space.sample()
            a1, _ = from_env.act(obs, explore=False)
            a2, _ = from_spaces.act(obs, explore=False)
            assert np.array_equal(a1, a2), (algo, name)
            assert not from_env.is_vector_env and not from_spaces.is_vector_env

            vector = cls(EnvSpec(env.observation_space, space, num_envs=3), **sizes)
            actions, _ = vector.act(np.stack([obs] * 3))
            assert vector.is_vector_env and np.shape(actions)[0] == 3, (algo, name)


def test_custom_extractors():
    """
    Agents with custom extractors (a CNN on 2x4x4 observations) train, act and
    reload, feedforward and recurrent, single env and 2 envs.
    """
    for algo, space, rec, n_envs in itertools.product(
        ["ppo", "a2c", "ddpg", "td3"], ["Discrete", "Box"], [False, True], [1, 2]
    ):
        run_case(algo, space, rec, n_envs, extractor=SmallCNN, obs_shape=IMAGE_SHAPE)


def test_extractor_networks():
    """
    Each network gets its own extractor (twin critics start different, targets
    as copies) and extractors need an output_size attribute.
    """
    env = DummyEnv(SPACES["Box"], obs_shape=IMAGE_SHAPE)
    td3 = TD3(EnvSpec.from_env(env), **nets(SmallCNN))
    e1 = td3.critic_1.encoder
    e2 = td3.critic_2.encoder
    assert e1 is not e2
    assert not all(torch.equal(a, b) for a, b in zip(e1.parameters(), e2.parameters()))
    for net, target in [
        (td3.actor, td3.actor_target),
        (td3.critic_1, td3.critic_target_1),
        (td3.critic_2, td3.critic_target_2),
    ]:
        pairs = zip(net.parameters(), target.parameters())
        assert all(torch.equal(a, b) for a, b in pairs)

    # An extractor must have an output_size attribute (32 = 2 * 4 * 4 inputs):
    def flat(space):
        return torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(32, 10), torch.nn.ReLU()
        )

    try:
        PPO(EnvSpec.from_env(env), **nets(flat))
    except ValueError as error:
        assert "output_size" in str(error)
    else:
        raise AssertionError("an extractor without output_size was accepted")

    def flat_with_size(space):
        module = flat(space)
        module.output_size = 10
        return module

    ppo = PPO(EnvSpec.from_env(env), **nets(flat_with_size))
    assert ppo.actor.torso.input_layer.in_features == 10
    action, _ = ppo.act(env.observation_space.sample())
    value, _ = ppo.estimate_value(env.observation_space.sample())
    assert np.shape(action) == (2,) and np.size(value) == 1

    # The torso after the extractor follows rec, d2rl and rec_first:
    assert isinstance(ppo.actor.torso, BaseMLPNet)
    rec_ppo = PPO(
        EnvSpec.from_env(env), **nets(SmallCNN, rec=True, rec_first=True, d2rl=True)
    )
    torso = rec_ppo.actor.torso
    assert isinstance(torso, BaseRecNet) and torso.rec_first and torso.d2rl

    # Without an extractor, flat observations go through FlatEncoder, which
    # takes flat observations only:
    flat_ppo = PPO(EnvSpec.from_env(DummyEnv(SPACES["Box"])), **nets())
    assert isinstance(flat_ppo.actor.encoder, FlatEncoder)
    assert isinstance(flat_ppo.critic.encoder, FlatEncoder)
    assert FlatEncoder((3,)).output_size == 3
    try:
        FlatEncoder(IMAGE_SHAPE)
    except ValueError as error:
        assert "does not match the network input" in str(error)
    else:
        raise AssertionError("FlatEncoder took 2x4x4 observations")


CNN_IMAGE_SHAPE = (3, 36, 36)  # The smallest image for the default CNN
OBS_SPACES = {
    "image": gymnasium.spaces.Box(0, 255, IMAGE_SHAPE, np.uint8),
    "cnn_image": gymnasium.spaces.Box(0, 255, CNN_IMAGE_SHAPE, np.uint8),
    "Discrete": gymnasium.spaces.Discrete(5),
    "MultiDiscrete": gymnasium.spaces.MultiDiscrete([2, 3]),
    "MultiBinary": gymnasium.spaces.MultiBinary((2, 3)),
}


def test_observation_spaces():
    """
    Agents and buffers take observations as the env returns them, keeping
    their shape and values: uint8 images (the default CNN for large enough
    ones, else an extractor: without one the agent raises), 2D MultiBinary
    observations (which need an extractor) and Discrete and MultiDiscrete
    indices. Single env, feedforward and recurrent.
    """
    for (name, obs_space), algo, rec in itertools.product(
        OBS_SPACES.items(), ["ppo", "a2c", "ddpg", "td3", "sac"], [False, True]
    ):
        case = (name, algo, f"rec={rec}")
        env = DummyEnv(SPACES["Box"], observation_space=obs_space)
        on_policy = algo in ON_POLICY
        kwargs = nets(rec=rec)
        cls = ON_POLICY[algo] if on_policy else OFF_POLICY[algo]
        if name == "cnn_image":
            # Images go through the default CNN:
            agent = cls(EnvSpec.from_env(env), **kwargs)
            assert isinstance(agent.actor.encoder, NatureCNN), case
        elif len(get_obs_shape(obs_space)) > 1:
            # Other multi-dimensional observations need an extractor:
            message = (
                "too small for the default CNN"
                if name == "image"
                else "does not match the network input"
            )
            try:
                cls(EnvSpec.from_env(env), **kwargs)
            except ValueError as error:
                assert message in str(error), case
            else:
                raise AssertionError(f"no error without an extractor: {case}")
            # An extractor that flattens them:
            agent = cls(EnvSpec.from_env(env), **nets(FlattenToVector, rec=rec))
        else:
            agent = cls(EnvSpec.from_env(env), **kwargs)
        if on_policy and rec:
            buffer = RecOnPolicyBuffer(EnvSpec.from_env(env), sequence_length=4)
        elif on_policy:
            buffer = OnPolicyBuffer(EnvSpec.from_env(env))
        elif rec:
            buffer = RecReplayBuffer(
                EnvSpec.from_env(env), capacity=100, sequence_length=4
            )
        else:
            buffer = ReplayBuffer(EnvSpec.from_env(env), capacity=100)

        obs, _ = env.reset(seed=0)
        h_actor, h_critic = agent.reset()
        for _ in range(20):
            action, next_h_actor = agent.act(obs, hidden=h_actor)
            next_obs, reward, terminal, truncated, _ = env.step(
                agent.transform_action_for_env(action)
            )
            done = terminal or truncated
            transition = {
                "observation": obs,
                "action": action,
                "reward": reward,
                "next_observation": next_obs,
                "done": done,
                "terminal": terminal,
                "hidden_actor": h_actor,
            }
            if on_policy:
                value, next_h_critic = agent.estimate_value(obs, hidden=h_critic)
                next_value, _ = agent.estimate_value(next_obs, hidden=next_h_critic)
                transition.update(
                    value=value, next_value=next_value, hidden_critic=h_critic
                )
                h_critic = next_h_critic
            buffer.push(**transition)
            obs, h_actor = next_obs, next_h_actor
            if done:
                obs, _ = env.reset()
                h_actor, h_critic = agent.reset()

        batch = buffer.sample() if on_policy else buffer.sample(8)
        obs_shape = tuple(batch.observations.shape[1 + rec :])
        assert obs_shape == agent.obs_shape, (case, obs_shape)
        check_finite(agent.update(batch), case)


def test_default_cnn():
    """
    The default CNN (NatureCNN) takes (C, H, W) or (H, W) images of at least
    36x36, and divides them by 255 with normalize_images (by default for
    uint8 observations). Agents use it for uint8 (C, H, W) images with
    bounds 0-255 (cnn=None), for any with cnn=True and never with cnn=False;
    each network gets its own, and the critics' action joins after it.
    """
    # Output shapes, with a channel added to (H, W) images:
    for shape in [(3, 36, 36), (36, 36), (4, 84, 84)]:
        cnn = NatureCNN(shape, features_dim=64)
        assert cnn.output_size == 64, shape
        assert cnn(torch.rand(5, *shape)).shape == (5, 64), shape

    # Other shapes raise, including (H, W, C) images (taken as C=36, W=3):
    for shape in [(36, 36, 3), (3, 20, 36), (36,), (1, 3, 36, 36)]:
        try:
            NatureCNN(shape)
        except ValueError as error:
            assert "default CNN" in str(error), shape
        else:
            raise AssertionError(f"the default CNN accepted {shape}")

    # normalize_images divides by 255:
    scaled = NatureCNN(CNN_IMAGE_SHAPE, normalize_images=True)
    plain = NatureCNN(CNN_IMAGE_SHAPE)
    plain.load_state_dict(scaled.state_dict())
    ones = torch.ones(2, *CNN_IMAGE_SHAPE)
    assert torch.allclose(scaled(255 * ones), plain(ones))

    image = gymnasium.spaces.Box(0, 255, CNN_IMAGE_SHAPE, np.uint8)
    float_image = gymnasium.spaces.Box(-1, 1, CNN_IMAGE_SHAPE)
    for algo, cls in {**ON_POLICY, **OFF_POLICY}.items():
        # cnn=None: only for uint8 images with bounds 0-255:
        agent = cls(
            EnvSpec.from_env(DummyEnv(SPACES["Box"], observation_space=image)), **nets()
        )
        assert isinstance(agent.actor.encoder, NatureCNN), algo
        assert agent.actor.encoder.normalize_images, algo
        # normalize_images=False keeps the values:
        agent = cls(
            EnvSpec.from_env(DummyEnv(SPACES["Box"], observation_space=image)),
            **nets(normalize_images=False),
        )
        assert not agent.actor.encoder.normalize_images, algo
        assert agent.actor.obs_shape == CNN_IMAGE_SHAPE, algo
        assert isinstance(agent.critic.encoder, NatureCNN), algo
        float_env = DummyEnv(SPACES["Box"], observation_space=float_image)
        try:
            cls(EnvSpec.from_env(float_env), **nets())
        except ValueError as error:
            assert "cnn=True" in str(error), algo
        else:
            raise AssertionError(f"{algo} took float images without cnn=True")
        # cnn=True: for any images (float ones not normalized by default):
        agent = cls(EnvSpec.from_env(float_env), **nets(cnn=True))
        assert isinstance(agent.actor.encoder, NatureCNN), algo
        assert not agent.actor.encoder.normalize_images, algo
        agent = cls(
            EnvSpec.from_env(float_env), **nets(cnn=True, normalize_images=True)
        )
        assert agent.critic.encoder.normalize_images, algo
        # normalize_images=True needs the default CNN:
        try:
            cls(EnvSpec.from_env(float_env), **nets(cnn=False, normalize_images=True))
        except ValueError as error:
            assert "normalize_images" in str(error), algo
        else:
            raise AssertionError(f"{algo} took normalize_images without the CNN")
        # Not with an extractor:
        try:
            cls(EnvSpec.from_env(float_env), **nets(SmallCNN, cnn=True))
        except ValueError as error:
            assert "use one of them" in str(error), algo
        else:
            raise AssertionError(f"{algo} took cnn=True and an extractor")

    # Each network has its own CNN (twin critics start different, targets
    # as copies), and Q-values take the action after the CNN:
    td3 = TD3(
        EnvSpec.from_env(DummyEnv(SPACES["Box"], observation_space=image)), **nets()
    )
    c1, c2 = td3.critic_1.encoder, td3.critic_2.encoder
    assert c1 is not c2 and c1 is not td3.actor.encoder
    assert not all(torch.equal(a, b) for a, b in zip(c1.parameters(), c2.parameters()))
    obs = torch.randint(0, 256, (4, *CNN_IMAGE_SHAPE)).float().to(DEVICE)
    actions = torch.zeros(4, 2, device=DEVICE)
    q_value, _ = td3.critic_1(obs, actions)
    assert q_value.shape == (4, 1)


def test_td3_policy_smoothing():
    """
    TD3 target policy smoothing: noise on the actions (Box) or on the logits
    (relaxed actions) keeps the actions valid; without noise nothing changes.
    """
    torch.manual_seed(0)
    obs = (torch.rand(256, 3) * 2 - 1).to(DEVICE)
    for name in OFF_POLICY_SPACES:
        space = SPACES[name]
        agent = TD3(EnvSpec.from_env(DummyEnv(space)), **nets())
        with torch.no_grad():
            plain, _ = agent.actor_target.act(obs)
            smoothed = agent._apply_policy_smoothing(obs)
            agent.noise_target = 0.0
            unchanged = agent._apply_policy_smoothing(obs)
        assert smoothed.shape == plain.shape, name
        assert torch.allclose(unchanged, plain, atol=1e-6), name
        assert not torch.allclose(smoothed, plain), name
        if name == "Box":
            low = torch.as_tensor(space.low, device=DEVICE)
            high = torch.as_tensor(space.high, device=DEVICE)
            assert (smoothed >= low - 1e-6).all(), name
            assert (smoothed <= high + 1e-6).all(), name
            assert ((smoothed - plain).abs() <= agent.noise_clip + 1e-6).all(), name
        else:
            assert ((smoothed >= 0) & (smoothed <= 1)).all(), name
            if name != "MultiBinary":
                # Each sub-space is still a distribution:
                sizes = [space.n] if name == "Discrete" else list(space.nvec)
                ones = torch.ones(len(obs), device=DEVICE)
                for part in torch.split(smoothed, sizes, dim=-1):
                    assert torch.allclose(part.sum(-1), ones), name


def test_perturb_action():
    """
    perturb_action keeps the actions valid for each part of the space; on
    relaxed actions it is the same as the noise on the logits, and a Tuple
    action is its parts perturbed one by one.
    """
    torch.manual_seed(0)
    noise = lambda x: 0.3 * torch.randn_like(x)
    logits = torch.randn(64, 7)
    # Relaxed one-hot (Discrete parts of 3 and 4): noise on the logits.
    space = SPACES["MultiDiscrete"]
    action = torch.cat([lg.softmax(-1) for lg in logits.split([3, 4], -1)], -1)
    eps = torch.randn_like(logits)
    expected = torch.cat(
        [lg.softmax(-1) for lg in (logits + eps).split([3, 4], -1)], -1
    )
    noisy = perturb_action(action, space, lambda x: eps)
    assert torch.allclose(noisy, expected, atol=1e-5)
    # Relaxed Bernoulli: noise on the logits.
    space = SPACES["MultiBinary"]
    eps = torch.randn(64, 3)
    action = perturb_action(logits[:, :3].sigmoid(), space, lambda x: eps)
    assert torch.allclose(action, (logits[:, :3] + eps).sigmoid(), atol=1e-5)
    # Box: clipped to the bounds; Tuple: the parts as their spaces.
    space = SPACES["Tuple"]
    action = torch.cat([logits[:, :3].softmax(-1), 3 * logits[:, 3:5]], -1)
    noisy = perturb_action(action, space, noise)
    assert noisy.shape == action.shape
    assert torch.allclose(noisy[:, :3].sum(-1), torch.ones(64))
    assert (noisy[:, 3:].abs() <= 2).all()


def constant_mean_head(head_class, mean, **kwargs):
    """Gaussian head whose mean is a constant (zero weights, bias = mean)."""
    head = head_class(3, **kwargs)
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.copy_(torch.tensor(mean))
    return head


def test_dreamer_heads():
    """
    StraightThroughOneHotHead: hard one-hot samples whose gradient reaches
    the logits, the categorical's exact log probability and entropy, masks.
    state_dependent_std on the Gaussian heads: the std comes from the output
    layer (it varies with the features, at least min_std), samples are
    reparameterized and stay in the bounds; the defaults keep a learned
    log_std and their parameters.
    """
    torch.manual_seed(0)
    batch, f = 256, 5
    features = torch.randn(batch, f)

    head = StraightThroughOneHotHead(f, [3, 4])
    action = head.act(features, explore=True)
    parts = torch.split(action, [3, 4], dim=-1)
    assert all(((p == 0) | (p == 1)).all() and (p.sum(-1) == 1).all() for p in parts)
    (action * torch.randn_like(action)).sum().backward()
    assert head.linear.weight.grad.abs().sum() > 0
    reference = OneHotCategoricalHead(f, [3, 4])
    reference.load_state_dict(head.state_dict())
    with torch.no_grad():
        assert all(
            torch.allclose(x, y)
            for x, y in zip(head.evaluate(features, action), reference.evaluate(features, action))
        )
    mask = torch.ones(batch, 7)
    mask[:, [0, 4]] = 0
    masked = head.act(features, action_mask=mask, explore=True)
    assert (masked[:, [0, 4]] == 0).all()

    bounds = ([-1.0, -2.0], [1.0, 2.0])
    for head in [
        GaussianHead(f, 2, state_dependent_std=True, min_std=0.2),
        TruncatedGaussianHead(f, *bounds, state_dependent_std=True, min_std=0.2),
        SquashedGaussianHead(f, *bounds, state_dependent_std=True, min_std=0.2),
    ]:
        name = type(head).__name__
        assert head.linear.out_features == 4 and not hasattr(head, "log_std"), name
        dist = head._dist(features)
        std = dist.scale if hasattr(dist, "scale") else dist.stddev
        assert (std >= 0.2 - 1e-6).all() and std.std(0).min() > 0, name
        action = head.act(features, explore=True)
        action.sum().backward()
        assert head.linear.weight.grad.abs().sum() > 0, name
        if name != "GaussianHead":
            low, high = torch.tensor(bounds[0]), torch.tensor(bounds[1])
            assert (action >= low).all() and (action <= high).all(), name
    # The defaults are unchanged: a learned log_std, a mean-only output layer:
    for head in [
        GaussianHead(f, 2),
        TruncatedGaussianHead(f, *bounds),
        SquashedGaussianHead(f, *bounds),
    ]:
        names = {n for n, _ in head.named_parameters()}
        assert names == {"linear.weight", "linear.bias", "log_std"}, names
        assert head.linear.out_features == 2


def test_gaussian_heads():
    """
    PPO and A2C use the unbounded Gaussian. Means far outside the bounds
    still give finite actions, log probabilities, entropies and gradients,
    and the truncated actions stay within the bounds.
    """
    for algo in ON_POLICY.values():
        agent = algo(EnvSpec.from_env(DummyEnv(SPACES["Box"])), **nets())
        assert type(agent.actor.head) is GaussianHead, algo

    torch.manual_seed(0)
    features = torch.zeros(1000, 3)
    heads = {
        GaussianHead: {"action_size": 2},
        TruncatedGaussianHead: {"low": [-1, -1], "high": [1, 1]},
    }
    for head_class, kwargs in heads.items():
        for mean in [[0.0, 0.5], [5.0, -5.0], [1e3, -1e3]]:
            for log_std in [0.0, -10.0]:
                case = (head_class.__name__, mean, log_std)
                head = constant_mean_head(head_class, mean, **kwargs)
                with torch.no_grad():
                    head.log_std.fill_(log_std)
                for explore in [True, False]:
                    action = head.act(features, explore=explore)
                    assert torch.isfinite(action).all(), (case, explore)
                    if head_class is TruncatedGaussianHead:
                        assert (action.abs() <= 1).all(), (case, explore)
                # Actions at the bounds, the hardest case for the log probs:
                action = action.clamp(-1, 1)
                log_prob, entropy = head.evaluate(features, action)
                assert torch.isfinite(log_prob).all(), case
                assert torch.isfinite(entropy).all(), case
                (log_prob.mean() + entropy.mean()).backward()
                for param in head.parameters():
                    assert torch.isfinite(param.grad).all(), case


def test_heads():
    """
    Every head gives actions [batch, action_size] in the agents' format and
    log probabilities and entropies [batch, 1]; masks remove actions; the
    Tuple head is its parts side by side; an index head's
    transform_action_for_env is the actor's.
    """
    torch.manual_seed(0)
    batch, f = 64, 5
    features = torch.randn(batch, f)
    heads = [
        OneHotCategoricalHead(f, [3, 4]),
        CategoricalHead(f, [3, 4]),
        BernoulliHead(f, 3),
        GaussianHead(f, 2),
        TruncatedGaussianHead(f, [-1, -2], [1, 2]),
        SquashedGaussianHead(f, [-1, -2], [1, 2]),
        RelaxedOneHotCategoricalHead(f, [3, 4]),
        RelaxedBernoulliHead(f, 3),
        TupleHead([OneHotCategoricalHead(f, [3]), GaussianHead(f, 2)]),
        StraightThroughOneHotHead(f, [3, 4]),
        GaussianHead(f, 2, state_dependent_std=True),
        TruncatedGaussianHead(f, [-1, -2], [1, 2], state_dependent_std=True),
        SquashedGaussianHead(f, [-1, -2], [1, 2], state_dependent_std=True),
    ]
    for head in heads:
        name = type(head).__name__
        for explore in [True, False]:
            action = head.act(features, explore=explore)
            assert action.shape == (batch, head.action_size), (name, explore)
            log_prob, entropy = head.evaluate(features, action)
            assert log_prob.shape == entropy.shape == (batch, 1), name
            assert torch.isfinite(log_prob).all(), (name, explore)
            action, log_prob, entropy = head.act_and_evaluate(
                features, explore=explore
            )
            assert action.shape == (batch, head.action_size), name
            assert log_prob.shape == entropy.shape == (batch, 1), name
            # One pass gives what act then evaluate give (same draws):
            torch.manual_seed(1)
            together = head.act_and_evaluate(features, explore=explore)
            torch.manual_seed(1)
            action = head.act(features, explore=explore)
            separate = (action, *head.evaluate(features, action))
            # (SquashedGaussianHead's evaluate recovers the pre-tanh value
            # with atanh, so its log probability matches to float precision):
            atol = 1e-4 if isinstance(head, SquashedGaussianHead) else 1e-6
            for x, y in zip(together, separate):
                assert torch.allclose(x, y, atol=atol), (name, explore)
        # Recurrent shapes [batch, seq_len, dim]:
        action = head.act(features.reshape(8, 8, f), explore=True)
        assert action.shape == (8, 8, head.action_size), name

    # One-hot actions: one 1 per sub-space; masked actions are never chosen:
    head = OneHotCategoricalHead(f, [3, 4])
    mask = torch.ones(batch, 7)
    mask[:, [0, 4]] = 0
    for explore in [True, False]:
        action = head.act(features, mask, explore=explore)
        assert torch.equal(action[:, :3].sum(-1), torch.ones(batch))
        assert torch.equal(action[:, 3:].sum(-1), torch.ones(batch))
        assert (action[:, [0, 4]] == 0).all(), explore
    # Relaxed one-hots are distributions per sub-space:
    action = RelaxedOneHotCategoricalHead(f, [3, 4]).act(features, explore=True)
    assert torch.allclose(action[:, :3].sum(-1), torch.ones(batch))
    # Relaxed heads: the log prob of a relaxed action is the categorical /
    # Bernoulli one with the action as a soft label, so for hard actions it is
    # exactly the categorical / Bernoulli log prob:
    head = RelaxedBernoulliHead(f, 3)
    logits = head.linear(features)
    hard = (torch.rand(batch, 3) < 0.5).float()
    log_prob, _ = head.evaluate(features, hard)
    expected = (
        torch.distributions.Bernoulli(logits=logits)
        .log_prob(hard)
        .sum(-1, keepdim=True)
    )
    assert torch.allclose(log_prob, expected, atol=1e-5)
    soft = torch.rand(batch, 3)
    log_prob, _ = head.evaluate(features, soft)
    p = torch.sigmoid(logits)
    expected = (soft * p.log() + (1 - soft) * (1 - p).log()).sum(-1, keepdim=True)
    assert torch.allclose(log_prob, expected, atol=1e-5)
    head = RelaxedOneHotCategoricalHead(f, [3, 4])
    hard = torch.cat(
        [
            torch.eye(3)[torch.randint(3, (batch,))],
            torch.eye(4)[torch.randint(4, (batch,))],
        ],
        -1,
    )
    log_prob, _ = head.evaluate(features, hard)
    lg_1, lg_2 = torch.split(head.linear(features), [3, 4], dim=-1)
    expected = (
        torch.distributions.OneHotCategorical(logits=lg_1).log_prob(hard[:, :3])
        + torch.distributions.OneHotCategorical(logits=lg_2).log_prob(hard[:, 3:])
    ).unsqueeze(-1)
    assert torch.allclose(log_prob, expected, atol=1e-5)
    # Bounded heads stay in their bounds:
    for head in [heads[4], heads[5]]:
        action = head.act(features, explore=True)
        assert (action[:, 0].abs() <= 1).all() and (action[:, 1].abs() <= 2).all()
    action = DeterministicHead(f, [-1, -2], [1, 2]).act(features)
    assert (action[:, 0].abs() <= 1).all() and (action[:, 1].abs() <= 2).all()

    # A Tuple head is its parts: actions side by side, log probs summed:
    part_1, part_2 = OneHotCategoricalHead(f, [3]), GaussianHead(f, 2)
    tuple_head = TupleHead([part_1, part_2])
    action = tuple_head.act(features, explore=True)
    log_prob, entropy = tuple_head.evaluate(features, action)
    lp_1, ent_1 = part_1.evaluate(features, action[:, :3])
    lp_2, ent_2 = part_2.evaluate(features, action[:, 3:])
    assert torch.allclose(log_prob, lp_1 + lp_2)
    assert torch.allclose(entropy, ent_1 + ent_2)

    # Index actions, with the head's conversion for the env used by the actor:
    actor = Actor(
        (f,), FlatEncoder((f,)), BaseMLPNet(f, WIDTH), CategoricalHead(WIDTH, [3, 4])
    )
    action, _ = actor.act(features)
    assert action.shape == (batch, 2) and actor.action_size == 2
    env_action = actor.transform_action_for_env(action[0].numpy())
    assert env_action.dtype == np.int64 and env_action.shape == (2,)
    agent = PPO(EnvSpec.from_env(DummyEnv(SPACES["MultiDiscrete"])), **nets())
    agent.actor = actor
    assert agent.transform_action_for_env(action[0].numpy()).shape == (2,)


class HybridActor(torch.nn.Module):
    """
    Example custom actor for Tuple(Discrete, Box) actions, written without the
    library's networks: one MLP, a one-hot categorical part and a Gaussian
    part. Actions are in the agents' format (the one-hot, then the values).
    """

    def __init__(self, observation_space, action_space, width=16):
        super().__init__()
        self.n = action_space[0].n
        box_size = action_space[1].shape[0]
        self.net = torch.nn.Sequential(
            torch.nn.Linear(observation_space.shape[0], width), torch.nn.Tanh()
        )
        self.logits = torch.nn.Linear(width, self.n)
        self.mean = torch.nn.Linear(width, box_size)
        self.log_std = torch.nn.Parameter(torch.zeros(box_size))

    def init_state(self, batch_size=1):
        return None  # Feedforward

    def _distributions(self, state):
        x = self.net(state)
        categorical = torch.distributions.OneHotCategorical(logits=self.logits(x))
        normal = torch.distributions.Normal(self.mean(x), self.log_std.exp())
        return categorical, normal

    def act(self, state, hidden=None, action_mask=None, explore=False):
        categorical, normal = self._distributions(state)
        if explore:
            one_hot, values = categorical.sample(), normal.sample()
        else:
            index = categorical.logits.argmax(-1)
            one_hot = torch.nn.functional.one_hot(index, self.n).float()
            values = normal.mean
        return torch.cat([one_hot, values], dim=-1), None

    def get_log_prob_entropy(self, state, action, hidden=None, action_mask=None):
        categorical, normal = self._distributions(state)
        one_hot, values = action[..., : self.n], action[..., self.n :]
        log_prob = categorical.log_prob(one_hot) + normal.log_prob(values).sum(-1)
        entropy = categorical.entropy() + normal.entropy().sum(-1)
        return log_prob.unsqueeze(-1), entropy.unsqueeze(-1), None


class SmallQCritic(torch.nn.Module):
    """Example custom Q-critic: an MLP on the observation and action."""

    def __init__(self, observation_space, action_space, width=16):
        super().__init__()
        input_size = observation_space.shape[0] + get_action_dim(action_space)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_size, width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, 1),
        )

    def init_state(self, batch_size=1):
        return None

    def forward(self, state, action, hidden=None):
        return self.net(torch.cat([state, action], dim=-1)), None


def test_custom_networks():
    """
    Agents train, act and reload with custom actor and critic classes, built
    as cls(observation_space, action_space, **kwargs) per network; get_model
    keeps the class and kwargs to rebuild the actor with load_actor.
    """
    hybrid = {"actor": HybridActor, "actor_kwargs": {"width": 8}}
    for algo, n_envs in itertools.product(ON_POLICY, [1, 2]):
        run_case(algo, "Tuple", False, n_envs, networks=hybrid)
    q_critic = {"critic": SmallQCritic, "critic_kwargs": {"width": 8}}
    for algo, n_envs in itertools.product(["ddpg", "td3"], [1, 2]):
        run_case(algo, "Box", False, n_envs, networks=q_critic)
    td3 = TD3(EnvSpec.from_env(DummyEnv(SPACES["Box"])), **q_critic)
    assert isinstance(td3.critic_2, SmallQCritic)
    assert td3.critic_2 is not td3.critic_1 and td3.critic_target_1 is not td3.critic_1

    # get_model and load_actor, for a custom and a recurrent default actor:
    env = DummyEnv(SPACES["Tuple"])
    obs = np.stack([env.observation_space.sample() for _ in range(5)])
    for kwargs in [hybrid, nets(rec=True, rec_type="lstm")]:
        agent = PPO(EnvSpec.from_env(env), **kwargs)
        model = agent.get_model()
        assert model["actor_class"] is type(agent.actor)
        assert model["actor_kwargs"] == agent.actor_kwargs
        actor = load_actor(model, EnvSpec.from_env(env)).to(DEVICE)
        state = torch.from_numpy(obs).float().to(DEVICE)
        if agent.rec:
            state = state.unsqueeze(1)
        with torch.no_grad():
            a1, _ = agent.actor.act(state, hidden=agent.actor.init_state(5))
            a2, _ = actor.act(state, hidden=actor.init_state(5))
        assert torch.allclose(a1, a2), kwargs


def test_mixed_recurrence():
    """
    A recurrent actor with a feedforward critic, and the reverse, train, act
    and reload: the data comes in sequences [batch, seq_len, ...] and the
    feedforward network processes them without a hidden state (also after an
    extractor, which gets the leading dimensions merged).
    """
    for (
        algo,
        (rec_actor, rec_critic),
        n_envs,
        (extractor, obs_shape),
    ) in itertools.product(
        ["ppo", "a2c", "ddpg", "td3", "sac"],
        [(True, False), (False, True)],
        [1, 2],
        [(None, (3,)), (SmallCNN, IMAGE_SHAPE)],
    ):
        networks = nets(extractor)
        networks["actor_kwargs"]["rec"] = rec_actor
        networks["critic_kwargs"]["rec"] = rec_critic
        run_case(algo, "Box", True, n_envs, obs_shape=obs_shape, networks=networks)
        agent, _, _ = make_agent_and_buffer(
            algo, "Box", True, n_envs, obs_shape=obs_shape, networks=networks
        )
        flags = (agent.rec_actor, agent.rec_critic, agent.rec)
        assert flags == (rec_actor, rec_critic, True), (algo, flags)


class ActOnlyActor(torch.nn.Module):
    """
    Custom Box actor with only init_state and act: enough for DDPG and TD3,
    not for PPO and A2C (no get_log_prob_entropy).
    """

    def __init__(self, observation_space, action_space):
        super().__init__()
        self.high = float(action_space.high[0])
        self.linear = torch.nn.Linear(
            observation_space.shape[0], get_action_dim(action_space)
        )

    def init_state(self, batch_size=1):
        return None

    def act(self, state, hidden=None, action_mask=None, explore=False):
        return torch.tanh(self.linear(state)) * self.high, None


class WrongSizeActor(ActOnlyActor):
    """Returns one value fewer than the action size."""

    def act(self, state, hidden=None, action_mask=None, explore=False):
        action, hidden = super().act(state, hidden, action_mask, explore)
        return action[..., :-1], hidden


class OutOfSpaceActor(ActOnlyActor):
    """Converts its actions for the env outside of the action space."""

    def transform_action_for_env(self, action):
        return np.full(np.shape(action), 10.0, dtype=np.float32)


class DetachedActor(ActOnlyActor):
    """Its actions do not depend on its parameters (no gradient)."""

    def act(self, state, hidden=None, action_mask=None, explore=False):
        action, hidden = super().act(state, hidden, action_mask, explore)
        return action.detach(), hidden


def test_check_agent():
    """
    check_agent passes for the default networks (feedforward, recurrent,
    mixed, single env and 2 envs) and for valid custom ones, and raises an
    AgentCheckError naming the problem for invalid ones. The agent given is
    not changed.
    """
    box_env = DummyEnv(SPACES["Box"])
    box_spec = EnvSpec.from_env(box_env)
    for (algo, cls), name, (rec_actor, rec_critic), num_envs in itertools.product(
        {**ON_POLICY, **OFF_POLICY}.items(),
        ["Box", "Discrete", "MultiBinary"],
        [(False, False), (True, True), (True, False)],
        [None, 2],
    ):
        networks = nets()
        networks["actor_kwargs"]["rec"] = rec_actor
        networks["critic_kwargs"]["rec"] = rec_critic
        spec = EnvSpec(box_env.observation_space, SPACES[name], num_envs=num_envs)
        agent = cls(spec, **networks)
        before = [p.clone() for p in agent.actor.parameters()]
        summary = check_agent(agent, n_steps=32)
        case = (algo, name, rec_actor, rec_critic, num_envs)
        assert summary["rec_actor"] == rec_actor, case
        assert summary["rec_critic"] == rec_critic, case
        after = list(agent.actor.parameters())
        assert all(torch.equal(b, a) for b, a in zip(before, after)), case

    # Valid custom networks, and masks:
    check_agent(PPO(EnvSpec.from_env(DummyEnv(SPACES["Tuple"])), actor=HybridActor))
    check_agent(TD3(box_spec, actor=ActOnlyActor, critic=SmallQCritic))
    check_agent(
        PPO(EnvSpec.from_env(DummyEnv(SPACES["MultiDiscrete"])), masking=True, **nets())
    )

    # Invalid ones:
    shared = SmallCNN(DummyEnv(SPACES["Box"], obs_shape=IMAGE_SHAPE).observation_space)
    for build, message in [
        (lambda: PPO(box_spec, actor=ActOnlyActor), "get_log_prob_entropy"),
        (lambda: TD3(box_spec, actor=WrongSizeActor), "expected (2,)"),
        (lambda: DDPG(box_spec, actor=OutOfSpaceActor), "not in the action space"),
        (lambda: DDPG(box_spec, actor=DetachedActor), "agent.update"),
        (
            lambda: TD3(
                EnvSpec.from_env(DummyEnv(SPACES["Box"], obs_shape=IMAGE_SHAPE)),
                **nets(lambda space: shared),
            ),
            "share parameters",
        ),
    ]:
        try:
            check_agent(build(), n_steps=32)
        except AgentCheckError as error:
            assert message in str(error), (message, str(error))
        else:
            raise AssertionError(f"check_agent passed, expected: {message}")


def test_sac_temperature():
    """
    SAC's default target entropy per action space (-dim for Box, 0.2 of the
    maximum entropy for the relaxed discrete actors), alpha kept within
    min_alpha / max_alpha, and a fixed alpha without auto_alpha.
    """
    expected = {
        "Box": -2.0,
        "Discrete": 0.2 * np.log(SPACES["Discrete"].n),
        "MultiDiscrete": 0.2 * np.sum(np.log(SPACES["MultiDiscrete"].nvec)),
        "MultiBinary": 0.2 * SPACES["MultiBinary"].n * np.log(2.0),
    }
    for name, target in expected.items():
        agent = SAC(EnvSpec.from_env(DummyEnv(SPACES[name])), **nets())
        assert np.isclose(agent.target_entropy, target), (name, agent.target_entropy)
    agent = SAC(
        EnvSpec.from_env(DummyEnv(SPACES["Discrete"])),
        target_entropy=0.5,
        target_entropy_factor=0.9,
        **nets(),
    )
    assert agent.target_entropy == 0.5

    # Bounds: a target entropy far above the reachable one pushes alpha up:
    torch.manual_seed(0)
    agent, buffer, env = make_agent_and_buffer("sac", "Discrete", False, 1)
    agent.target_entropy = 100.0
    agent.max_alpha = 0.25
    agent.alpha_optim.param_groups[0]["lr"] = 0.1
    fill_and_update(agent, buffer, env)
    assert agent.alpha.item() <= 0.25 + 1e-6 and agent.alpha.item() > 0.2

    # Fixed alpha:
    agent, buffer, env = make_agent_and_buffer(
        "sac", "Box", False, 1, networks={"auto_alpha": False, "alpha": 0.05}
    )
    fill_and_update(agent, buffer, env)
    assert np.isclose(agent.alpha.item(), 0.05) and agent.alpha_optim is None


def test_sac_entropy_term():
    """
    SAC's entropy term: the exact entropy of the policy for the discrete
    spaces (the same for every sampled action, with a gradient to the
    logits), -log pi(a|s) of the sample for Box.
    """
    torch.manual_seed(0)
    for name in ["Discrete", "MultiDiscrete", "MultiBinary", "Box"]:
        agent = SAC(EnvSpec.from_env(DummyEnv(SPACES[name])), **nets())
        assert agent.exact_entropy == (name != "Box"), name
        obs = torch.randn(16, 3, device=DEVICE)
        actions, log_probs, entropy, _ = agent.actor.act_and_evaluate(obs, explore=True)
        term = agent._entropy_term(log_probs, entropy)
        if name == "Box":
            assert torch.equal(term, -log_probs)
            continue
        assert torch.equal(term, entropy)
        # Independent of the sample: another draw gives the same entropy:
        other, _, entropy_2, _ = agent.actor.act_and_evaluate(obs, explore=True)
        assert not torch.allclose(actions, other) and torch.allclose(entropy, entropy_2)
        # The exact entropy of the head's distributions:
        logits = agent.actor.logits(obs)
        if name == "MultiBinary":
            exact = torch.distributions.Bernoulli(logits=logits).entropy().sum(-1)
        else:
            sizes = [SPACES[name].n] if name == "Discrete" else list(SPACES[name].nvec)
            exact = sum(
                torch.distributions.Categorical(logits=lg).entropy()
                for lg in torch.split(logits, sizes, dim=-1)
            )
        assert torch.allclose(entropy[:, 0], exact, atol=1e-5), name
        # Its gradient reaches the actor's output layer:
        agent.actor.zero_grad()
        entropy.sum().backward()
        assert agent.actor.head.linear.weight.grad.abs().sum() > 0, name


def fill_and_update(agent, buffer, env, n_steps=40, n_updates=5, batch_size=8):
    """A short rollout into a replay buffer, then n_updates updates."""
    obs, _ = env.reset(seed=0)
    for _ in range(n_steps):
        action, _ = agent.act(obs)
        next_obs, reward, terminal, truncated, _ = env.step(
            agent.transform_action_for_env(action)
        )
        buffer.push(
            observation=obs,
            action=action,
            reward=reward,
            next_observation=next_obs,
            done=terminal or truncated,
            terminal=terminal,
        )
        obs = env.reset()[0] if terminal or truncated else next_obs
    for _ in range(n_updates):
        check_finite(agent.update(buffer.sample(batch_size)), "fill_and_update")


def test_deterministic_actor_options():
    """
    DDPG and TD3 with actor_action="sample" and logit_reg train (feedforward
    and recurrent, relaxed and Box actions). "sample" changes the actor
    update for relaxed actions only (Box actions are the same as "mode").
    Wrong options raise.
    """
    options = {"actor_action": "sample", "logit_reg": 1e-3}
    for algo, space, rec in itertools.product(
        ["ddpg", "td3"], ["Discrete", "Box"], [False, True]
    ):
        run_case(algo, space, rec, 1, networks={**nets(rec=rec), **options})

    def actor_after_updates(algo, space, actor_action):
        torch.manual_seed(0)
        np.random.seed(0)
        agent, buffer, env = make_agent_and_buffer(
            algo, space, False, 1, networks={"actor_action": actor_action}
        )
        if agent.noise is not None:
            agent.noise.seed(0)
        # DummyEnv draws its observations from its observation space:
        env.observation_space.seed(0)
        fill_and_update(agent, buffer, env)
            
        return [p.detach().clone() for p in agent.actor.parameters()]

    for algo in ["ddpg", "td3"]:
        for space, same in [("Box", True), ("Discrete", False)]:
            mode = actor_after_updates(algo, space, "mode")
            sample = actor_after_updates(algo, space, "sample")
            equal = all(torch.allclose(a, b) for a, b in zip(mode, sample))
            assert equal == same, (algo, space)

    # The actor's logits: the head's output layer, before the activation:
    agent = DDPG(EnvSpec.from_env(DummyEnv(SPACES["MultiDiscrete"])), **nets())
    obs = torch.randn(4, 3, device=DEVICE)
    assert agent.actor.logits(obs).shape == (4, 7)
    # Wrong options:
    box_spec = EnvSpec.from_env(DummyEnv(SPACES["Box"]))
    for build, message in [
        (lambda: TD3(box_spec, actor_action="noise"), "actor_action"),
        (lambda: DDPG(box_spec, actor=ActOnlyActor, logit_reg=1e-3), "logits"),
    ]:
        try:
            build()
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f"no error: {message}")


def test_exploration_noise():
    """
    The noises work on action tensors with a draw per row (per env), from
    their own seeded generator, clipped to the bounds; NormalNoise's std is
    sigma times the half-range of each dimension; OUNoise keeps one process
    per row, restarted by reset (all rows or some). act is act_tensor on the
    formatted observations, as numpy; DDPG and TD3 (both NormalNoise by
    default) add their noise in act_tensor, so 2 envs get different noise;
    reset_noise restarts it.
    """
    box = gymnasium.spaces.Box(-2, 2, (2,))
    zeros = torch.zeros(4, 2)
    for noise_class in [NormalNoise, OUNoise]:
        noise = noise_class(box)
        noise.seed(0)
        first = noise.get_action(zeros)
        assert first.shape == (4, 2) and torch.is_tensor(first)
        assert not torch.allclose(first[0], first[1]), noise_class
        noise.seed(0)
        noise.reset()
        assert torch.equal(noise.get_action(zeros), first), noise_class
        big = noise.get_action(torch.full((4, 2), 10.0))
        assert (big <= 2).all() and (big >= -2).all(), noise_class
    # OU: one process per row, a new shape needs a reset:
    noise = OUNoise(box)
    noise.get_action(zeros)
    assert noise.state.shape == (4, 2)
    try:
        noise.get_action(torch.zeros(3, 2))
    except ValueError as error:
        assert "reset" in str(error)
    else:
        raise AssertionError("no error for a new shape")
    noise.reset()
    assert noise.get_action(torch.zeros(3, 2)).shape == (3, 2)
    noise.get_action(torch.zeros(3, 2))
    noise.reset(np.array([True, False, True]))
    assert (noise.state[[0, 2]] == 0).all() and (noise.state[1] != 0).all()

    # NormalNoise's std, relative to each dimension's half-range:
    many = torch.zeros(20000, 2)
    uneven = gymnasium.spaces.Box(np.array([0.0, -4.0]), np.array([1.0, 4.0]))
    for space, sigma, center, std in [
        (uneven, 0.1, [0.5, 0.0], [0.05, 0.4]),
        (box, [0.1, 0.2], [0.0, 0.0], [0.2, 0.4]),
    ]:
        noise = NormalNoise(space, sigma=sigma)
        drawn = noise.get_action(many + torch.tensor(center)).std(0)
        assert torch.allclose(drawn, torch.tensor(std), rtol=0.05), (drawn, std)

    env = DummyEnv(SPACES["Box"])
    obs_space = env.observation_space
    for cls in [DDPG, TD3]:
        agent = cls(
            EnvSpec(obs_space, box, num_envs=2), noise=NormalNoise(box), **nets()
        )
        obs = np.zeros((2, *obs_space.shape), dtype=np.float32)
        action, _ = agent.act(obs, explore=True)
        assert action.shape == (2, 2) and not np.allclose(action[0], action[1])
        greedy, _ = agent.act(obs, explore=False)
        assert np.allclose(greedy[0], greedy[1])
        tensor, _ = agent.act_tensor(torch.zeros(5, *obs_space.shape, device=DEVICE))
        assert tensor.shape == (5, 2) and tensor.device.type == DEVICE.type
        assert isinstance(cls(EnvSpec(obs_space, box), **nets()).noise, NormalNoise)
        # reset_noise restarts the noise of the envs given:
        agent.noise = OUNoise(box)
        agent.act(obs)
        agent.act(obs)
        agent.reset_noise(np.array([True, False]))
        assert (agent.noise.state[0] == 0).all() and (agent.noise.state[1] != 0).all()
        agent.reset_noise()
        assert agent.noise.state is None
    # act == act_tensor on the formatted observations:
    agent = SAC(EnvSpec(obs_space, box), **nets())
    obs = obs_space.sample()
    action, _ = agent.act(obs, explore=False)
    tensor, _ = agent.act_tensor(agent._obs_to_batch(obs), explore=False)
    assert action.shape == (2,) and np.allclose(action, tensor.cpu().numpy()[0])


def test_on_policy_agents():
    for args, reason in run_all(ON_POLICY):
        print(f"skipped {args}: {reason}")


def test_off_policy_agents():
    for args, reason in run_all(OFF_POLICY):
        print(f"skipped {args}: {reason}")


if __name__ == "__main__":
    test_extractor_networks()
    print("ok   test_extractor_networks")
    test_custom_extractors()
    print("ok   test_custom_extractors")
    test_agents_from_spec()
    print("ok   test_agents_from_spec")
    test_td3_policy_smoothing()
    print("ok   test_td3_policy_smoothing")
    test_perturb_action()
    print("ok   test_perturb_action")
    test_observation_spaces()
    print("ok   test_observation_spaces")
    test_default_cnn()
    print("ok   test_default_cnn")
    test_gaussian_heads()
    print("ok   test_gaussian_heads")
    test_heads()
    print("ok   test_heads")
    test_dreamer_heads()
    print("ok   test_dreamer_heads")
    test_custom_networks()
    print("ok   test_custom_networks")
    test_mixed_recurrence()
    print("ok   test_mixed_recurrence")
    test_check_agent()
    print("ok   test_check_agent")
    test_sac_temperature()
    print("ok   test_sac_temperature")
    test_sac_entropy_term()
    print("ok   test_sac_entropy_term")
    test_deterministic_actor_options()
    print("ok   test_deterministic_actor_options")
    test_exploration_noise()
    print("ok   test_exploration_noise")
    for algos in [ON_POLICY, OFF_POLICY]:
        for args in cases(algos):
            reason = known_issue(*args)
            if reason:
                print(f"skip {args}: {reason}")
                continue
            run_case(*args)
            print(f"ok   {args}")
    print("All agent smoke tests passed.")
