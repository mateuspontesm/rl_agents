"""
Tests of the multi-agent learners through their wrappers and buffers, on the
matrix games and a continuous game (TupleToDict):
- on-policy (MAPPO, MAA2C, OnPolicyWrapper, OnPolicyBufferMA): training runs
  with and without parameter sharing, centralized critic, recurrent networks
  and the agent index in the global state; learners per group; action masks;
- off-policy (MADDPG, MATD3, MASAC, OffPolicyWrapper, ReplayBufferMA,
  RecReplayBufferMA): training runs with and without parameter sharing,
  centralized critic and recurrent networks, on relaxed one-hot and Box
  actions; Q-values; learners per group.
And the drift guards: a single agent without a centralized critic reproduces
PPO / A2C / DDPG / TD3 / SAC exactly (feedforward and recurrent);
check_multi_agent (passing learners, and the problems it reports); and the
multi-agent runners (OnPolicyRunnerMA, OffPolicyRunnerMA).

Needs torch. Run with `python tests/test_multi_agent.py` or pytest.
"""

import itertools

import gymnasium
import numpy as np
import torch

from rl_agents.buffers.buffer import OnPolicyBuffer
from rl_agents.buffers.rec_buffer import RecOnPolicyBuffer
from rl_agents.multi_agent.adapters import TupleToDict
from rl_agents.buffers.multi_agent_buffers import (
    OnPolicyBufferMA,
    RecReplayBufferMA,
    ReplayBufferMA,
)
from rl_agents.buffers.rec_replay_buffer import RecReplayBuffer
from rl_agents.buffers.replay_buffer import ReplayBuffer
from rl_agents.common.checks import AgentCheckError, check_multi_agent
from rl_agents.common.env_spec import EnvSpec
from rl_agents.multi_agent.maa2c import MAA2C
from rl_agents.multi_agent.maddpg import MADDPG
from rl_agents.multi_agent.masac import MASAC
from rl_agents.multi_agent.mappo import MAPPO
from rl_agents.multi_agent.matd3 import MATD3
from rl_agents.multi_agent.matrix_games import create_climbing_game
from rl_agents.multi_agent.multi_agent_utils import MultiAgentSpec, group_values
from rl_agents.multi_agent.wrappers import OffPolicyWrapper, OnPolicyWrapper
from rl_agents.runners.multi_agent_runner import OffPolicyRunnerMA, OnPolicyRunnerMA
from rl_agents.single_agent.a2c import A2C
from rl_agents.single_agent.ddpg import DDPG
from rl_agents.single_agent.ppo import PPO
from rl_agents.single_agent.sac import SAC
from rl_agents.single_agent.td3 import TD3

WIDTH = 16
LEARNERS = {"mappo": MAPPO, "maa2c": MAA2C}
OFF_POLICY_LEARNERS = {"maddpg": MADDPG, "matd3": MATD3, "masac": MASAC}


def nets(rec=False):
    return {
        "actor_kwargs": {"actor_width": WIDTH, "rec": rec},
        "critic_kwargs": {"critic_width": WIDTH, "rec": rec},
    }


def check_finite(info, case):
    for group, group_info in info.items():
        for key, value in group_info.items():
            assert np.all(np.isfinite(value)), (case, group, key, value)


def run_multi_agent(env, agent, buffer, n_steps, rollout, action_masks=None, seed=0):
    """
    A training loop over per-agent dicts; returns the actions taken and the
    number of updates.
    """
    observations, _ = env.reset(seed=seed)
    h_actor, h_critic = agent.reset()
    taken, n_updates = [], 0
    for step in range(n_steps):
        actions, next_h_actor = agent.act(observations, h_actor, action_masks)
        values, next_h_critic = agent.estimate_value(observations, hidden=h_critic)
        env_actions = agent.transform_action_for_env(actions)
        for name, action in env_actions.items():
            assert env.action_space(name).contains(action), (name, action)
        next_observations, rewards, terminations, truncations, _ = env.step(env_actions)
        next_values, _ = agent.estimate_value(next_observations, hidden=next_h_critic)
        buffer.push(
            observations,
            actions,
            rewards,
            next_observations,
            terminations,
            truncations,
            values,
            next_values,
            hidden_actor=h_actor,
            hidden_critic=h_critic,
            action_masks=action_masks,
        )
        taken.append(env_actions)
        observations, h_actor, h_critic = next_observations, next_h_actor, next_h_critic
        if any(terminations.values()) or any(truncations.values()):
            observations, _ = env.reset()
            h_actor, h_critic = agent.reset()
        if (step + 1) % rollout == 0:
            check_finite(agent.update(buffer.sample()), "update")
            buffer.reset()
            n_updates += 1
    return taken, n_updates


def test_training_runs():
    """
    MAPPO and MAA2C train on the climbing game with and without parameter
    sharing, centralized critic and recurrent networks; the saved actors load
    back.
    """
    for (name, learner), sharing, centralized, rec in itertools.product(
        LEARNERS.items(), [False, True], [True, False], [False, True]
    ):
        case = (name, f"sharing={sharing}", f"centralized={centralized}", f"rec={rec}")
        torch.manual_seed(0)
        env = TupleToDict(create_climbing_game(ep_length=10))
        spec = MultiAgentSpec.from_env(
            env, parameter_sharing=sharing, centralized_critic=centralized
        )
        agent = OnPolicyWrapper(spec, learner=learner, **nets(rec))
        assert all(r == rec for r in agent.recurrent.values()), case
        buffer = OnPolicyBufferMA(
            spec, recurrent=agent.recurrent, sequence_length=4, gamma=0.9
        )
        _, n_updates = run_multi_agent(env, agent, buffer, n_steps=80, rollout=40)
        assert n_updates == 2, case
        models = agent.get_model()
        agent.load_actor_states(models)
        assert set(models) == set(spec.groups), case


def test_global_obs_id_and_env_state():
    """The critic's input with the agent index, and with an env state."""
    torch.manual_seed(0)
    env = TupleToDict(create_climbing_game(ep_length=10))
    spec = MultiAgentSpec.from_env(env, parameter_sharing=True, global_obs_id=True)
    agent = OnPolicyWrapper(spec, **nets())
    critic = agent.learners["group_0"].critic
    assert critic.encoder.output_size == 6 + 6 + 2
    buffer = OnPolicyBufferMA(spec, recurrent=agent.recurrent)
    run_multi_agent(env, agent, buffer, n_steps=40, rollout=20)

    # An env state (here a constant vector) instead of the observations:
    state_space = gymnasium.spaces.Box(-1, 1, (4,))
    spec = MultiAgentSpec.from_env(env, state_space=state_space)
    agent = OnPolicyWrapper(spec, **nets())
    observations, _ = env.reset(seed=0)
    h_actor, h_critic = agent.reset()
    values, _ = agent.estimate_value(observations, state=np.zeros(4), hidden=h_critic)
    assert set(values) == set(spec.agents)


def test_learners_per_group():
    """A group can get its own learner (here MAA2C next to MAPPO)."""
    torch.manual_seed(0)
    env = TupleToDict(create_climbing_game(ep_length=10))
    spec = MultiAgentSpec.from_env(env)
    other = MAA2C(spec, "agent_1", **nets())
    agent = OnPolicyWrapper(spec, learner=MAPPO, learners={"agent_1": other}, **nets())
    assert isinstance(agent.learners["agent_0"], MAPPO)
    assert agent.learners["agent_1"] is other
    buffer = OnPolicyBufferMA(spec, recurrent=agent.recurrent)
    run_multi_agent(env, agent, buffer, n_steps=40, rollout=20)


def test_action_masks():
    """With masking, masked actions are never taken (sharing and recurrent)."""
    for rec in [False, True]:
        torch.manual_seed(0)
        env = TupleToDict(create_climbing_game(ep_length=10))
        spec = MultiAgentSpec.from_env(env, parameter_sharing=True)
        agent = OnPolicyWrapper(spec, masking=True, **nets(rec))
        buffer = OnPolicyBufferMA(spec, recurrent=agent.recurrent, sequence_length=4)
        masks = {
            "agent_0": np.array([1, 0, 1], np.float32),
            "agent_1": np.array([0, 1, 1], np.float32),
        }
        taken, _ = run_multi_agent(env, agent, buffer, 60, 30, action_masks=masks)
        assert all(a["agent_0"] != 1 and a["agent_1"] != 0 for a in taken), rec


class TinyEnv(gymnasium.Env):
    """A seeded single-agent env for the drift guard."""

    observation_space = gymnasium.spaces.Box(-1, 1, (3,), np.float32)
    action_space = gymnasium.spaces.Discrete(3)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        reward = float(action == 1) - 0.1 * self.t
        terminated = bool(self.np_random.random() < 0.05)
        truncated = self.t >= 7 and not terminated
        return self._obs(), reward, terminated, truncated, {}

    def _obs(self):
        return self.np_random.uniform(-1, 1, 3).astype(np.float32)


def run_single_agent(cls, rec, n_steps=96, rollout=32):
    torch.manual_seed(0)
    env = TinyEnv()
    spec = EnvSpec.from_env(env)
    agent = cls(spec, **nets(rec))
    if rec:
        buffer = RecOnPolicyBuffer(spec, sequence_length=4, gamma=0.9)
    else:
        buffer = OnPolicyBuffer(spec, gamma=0.9)
    obs, _ = env.reset(seed=0)
    h_actor, h_critic = agent.reset()
    taken = []
    for step in range(n_steps):
        action, next_h_actor = agent.act(obs, hidden=h_actor)
        value, next_h_critic = agent.estimate_value(obs, hidden=h_critic)
        next_obs, reward, terminal, truncated, _ = env.step(
            agent.transform_action_for_env(action)
        )
        next_value, _ = agent.estimate_value(next_obs, hidden=next_h_critic)
        buffer.push(
            observation=obs,
            action=action,
            reward=reward,
            next_observation=next_obs,
            done=terminal or truncated,
            value=value,
            next_value=next_value,
            terminal=terminal,
            hidden_actor=h_actor,
            hidden_critic=h_critic,
        )
        taken.append(np.asarray(action))
        obs, h_actor, h_critic = next_obs, next_h_actor, next_h_critic
        if terminal or truncated:
            obs, _ = env.reset()
            h_actor, h_critic = agent.reset()
        if (step + 1) % rollout == 0:
            agent.update(buffer.sample())
            buffer.reset()
    return np.stack(taken), [p.detach().clone() for p in agent.actor.parameters()]


def run_one_agent_wrapper(learner, rec, n_steps=96, rollout=32):
    torch.manual_seed(0)
    env = TinyEnv()
    spec = MultiAgentSpec.build(
        {"solo": env.observation_space},
        {"solo": env.action_space},
        centralized_critic=False,
    )
    agent = OnPolicyWrapper(spec, learner=learner, **nets(rec))
    buffer = OnPolicyBufferMA(
        spec, recurrent=agent.recurrent, sequence_length=4, gamma=0.9
    )
    obs, _ = env.reset(seed=0)
    h_actor, h_critic = agent.reset()
    taken = []
    for step in range(n_steps):
        actions, next_h_actor = agent.act({"solo": obs}, h_actor)
        values, next_h_critic = agent.estimate_value({"solo": obs}, hidden=h_critic)
        env_action = agent.transform_action_for_env(actions)["solo"]
        next_obs, reward, terminal, truncated, _ = env.step(env_action)
        next_values, _ = agent.estimate_value({"solo": next_obs}, hidden=next_h_critic)
        buffer.push(
            {"solo": obs},
            actions,
            {"solo": reward},
            {"solo": next_obs},
            {"solo": terminal},
            {"solo": truncated},
            values,
            next_values,
            hidden_actor=h_actor,
            hidden_critic=h_critic,
        )
        taken.append(actions["solo"])
        obs, h_actor, h_critic = next_obs, next_h_actor, next_h_critic
        if terminal or truncated:
            obs, _ = env.reset()
            h_actor, h_critic = agent.reset()
        if (step + 1) % rollout == 0:
            agent.update(buffer.sample())
            buffer.reset()
    learner_ = agent.learners["solo"]
    return np.stack(taken), [p.detach().clone() for p in learner_.actor.parameters()]


def test_drift_guard():
    """
    One agent without a centralized critic is PPO / A2C: the same seeded run
    gives the same actions and actor weights. If this fails after a change to
    PPO or A2C, MAPPO / MAA2C need the same change.
    """
    for (single, multi), rec in itertools.product(
        [(PPO, MAPPO), (A2C, MAA2C)], [False, True]
    ):
        case = (single.__name__, f"rec={rec}")
        actions_1, params_1 = run_single_agent(single, rec)
        actions_2, params_2 = run_one_agent_wrapper(multi, rec)
        assert np.array_equal(actions_1, actions_2), case
        for p_1, p_2 in zip(params_1, params_2):
            assert torch.allclose(p_1, p_2, atol=1e-6), case


class ContinuousGame(gymnasium.Env):
    """
    Two agents with Box actions and a shared reward, -|a_0 + a_1| (they must
    cancel each other), per-agent tuples as the matrix games.
    """

    def __init__(self, ep_length=10):
        self.ep_length = ep_length
        box = gymnasium.spaces.Box(-1, 1, (2,), np.float32)
        self.action_space = gymnasium.spaces.Tuple([box, box])
        obs = gymnasium.spaces.Box(-1, 1, (3,), np.float32)
        self.observation_space = gymnasium.spaces.Tuple([obs, obs])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._observations(), {}

    def step(self, actions):
        self.t += 1
        reward = -float(np.abs(np.asarray(actions[0]) + np.asarray(actions[1])).sum())
        truncated = self.t >= self.ep_length
        return self._observations(), [reward, reward], False, truncated, {}

    def _observations(self):
        obs = self.np_random.uniform(-1, 1, 3).astype(np.float32)
        return (obs, obs.copy())


def run_off_policy(env, agent, buffer, n_steps, batch_size=16, start=32, seed=0):
    """
    A training loop over per-agent dicts (with the actors' hidden states for
    RecReplayBufferMA); returns the number of updates.
    """
    observations, _ = env.reset(seed=seed)
    h_actor, _ = agent.reset()
    n_updates = 0
    for step in range(n_steps):
        actions, next_h_actor = agent.act(observations, hidden=h_actor)
        env_actions = agent.transform_action_for_env(actions)
        for name, action in env_actions.items():
            assert env.action_space(name).contains(action), (name, action)
        next_observations, rewards, terminations, truncations, _ = env.step(env_actions)
        hidden = (
            {"hidden_actor": h_actor} if isinstance(buffer, RecReplayBufferMA) else {}
        )
        buffer.push(
            observations,
            actions,
            rewards,
            next_observations,
            terminations,
            truncations,
            **hidden,
        )
        observations, h_actor = next_observations, next_h_actor
        if any(terminations.values()) or any(truncations.values()):
            observations, _ = env.reset()
            h_actor, _ = agent.reset()
        if step >= start:
            info = agent.update(buffer.sample(batch_size))
            check_finite(info, "update")
            n_updates += 1
    return n_updates


def off_policy_nets(rec_actor=False, rec_critic=False):
    return {
        "actor_kwargs": {"actor_width": WIDTH, "rec": rec_actor},
        "critic_kwargs": {"critic_width": WIDTH, "rec": rec_critic},
    }


def test_off_policy_training_runs():
    """
    MADDPG, MATD3 and MASAC train on the climbing game (relaxed one-hot actions) and
    on a continuous game, with and without parameter sharing and centralized
    critic; Q-values per agent; the saved actors load back.
    """
    games = {
        "climbing": lambda: create_climbing_game(ep_length=10),
        "continuous": lambda: ContinuousGame(ep_length=10),
    }
    for (name, learner), (game, make_game), sharing, centralized in itertools.product(
        OFF_POLICY_LEARNERS.items(), games.items(), [False, True], [True, False]
    ):
        case = (name, game, f"sharing={sharing}", f"centralized={centralized}")
        torch.manual_seed(0)
        np.random.seed(0)
        env = TupleToDict(make_game())
        spec = MultiAgentSpec.from_env(
            env, parameter_sharing=sharing, centralized_critic=centralized
        )
        agent = OffPolicyWrapper(spec, learner=learner, **off_policy_nets())
        buffer = ReplayBufferMA(spec, capacity=500)
        assert run_off_policy(env, agent, buffer, n_steps=80) == 48, case
        observations, _ = env.reset(seed=1)
        actions, _ = agent.act(observations, explore=False)
        values, _ = agent.estimate_value(observations, actions)
        assert set(values) == set(spec.agents), case
        assert all(np.isfinite(v) for v in values.values()), case
        agent.load_actor_states(agent.get_model())


def test_off_policy_recurrent_training_runs():
    """
    MADDPG, MATD3 and MASAC train with recurrent networks on sequences from
    RecReplayBufferMA (the climbing game and the continuous game; with and
    without parameter sharing and centralized critic; recurrent actor and
    critic, or only one of them); the critic's Q-values take its hidden state.
    """
    games = {
        "climbing": lambda: create_climbing_game(ep_length=10),
        "continuous": lambda: ContinuousGame(ep_length=10),
    }
    cases = itertools.product(
        OFF_POLICY_LEARNERS.items(),
        games.items(),
        [(False, True), (True, False), (True, True)],
        [(True, True), (True, False), (False, True)],
    )
    for (name, learner), (game, make_game), (sharing, centralized), recs in cases:
        case = (name, game, f"sharing={sharing}", f"centralized={centralized}", recs)
        torch.manual_seed(0)
        np.random.seed(0)
        env = TupleToDict(make_game())
        spec = MultiAgentSpec.from_env(
            env, parameter_sharing=sharing, centralized_critic=centralized
        )
        agent = OffPolicyWrapper(spec, learner=learner, **off_policy_nets(*recs))
        assert all(agent.recurrent.values()), case
        learner_ = next(iter(agent.learners.values()))
        assert (learner_.rec_actor, learner_.rec_critic) == recs, case
        buffer = RecReplayBufferMA(spec, capacity=500, sequence_length=4)
        assert run_off_policy(env, agent, buffer, n_steps=60, batch_size=8) == 28, case
        observations, _ = env.reset(seed=1)
        h_actor, h_critic = agent.reset()
        actions, _ = agent.act(observations, hidden=h_actor, explore=False)
        if recs[1]:
            values, _ = agent.estimate_value(observations, actions, hidden=h_critic)
            assert all(np.isfinite(v) for v in values.values()), case
    # A recurrent actor needs its hidden state:
    agent = OffPolicyWrapper(spec, learner=MADDPG, **off_policy_nets(True, False))
    try:
        agent.act(observations)
    except ValueError as error:
        assert "hidden state" in str(error)
    else:
        raise AssertionError("no error without the actor's hidden state")


def test_off_policy_actor_options():
    """MADDPG and MATD3 train with actor_action="sample" and logit_reg."""
    for learner, centralized in itertools.product([MADDPG, MATD3], [True, False]):
        torch.manual_seed(0)
        np.random.seed(0)
        env = TupleToDict(create_climbing_game(ep_length=10))
        spec = MultiAgentSpec.from_env(env, centralized_critic=centralized)
        agent = OffPolicyWrapper(
            spec,
            learner=learner,
            actor_action="sample",
            logit_reg=1e-3,
            **off_policy_nets(),
        )
        buffer = ReplayBufferMA(spec, capacity=500)
        assert run_off_policy(env, agent, buffer, n_steps=60) == 28


def test_masac_own_actions():
    """
    MASAC reads each row's own part of the joint actions (for its log
    probabilities in the soft target) where _insert_actions writes it, with
    parameter sharing (rows step by step, the group's agents in order).
    """
    env = TupleToDict(create_climbing_game(ep_length=10))
    spec = MultiAgentSpec.from_env(env, parameter_sharing=True)
    group = next(iter(spec.groups))
    learner = MASAC(spec, group, **off_policy_nets())
    n_rows = 3 * learner.num_agents
    joint = torch.randn(n_rows, sum(e - s for s, e in spec.action_slices.values()))
    own = torch.randn(n_rows, learner.action_space.n)
    inserted = learner._insert_actions(joint, own)
    assert torch.equal(learner._own_actions(inserted), own)
    assert torch.equal(learner._own_actions(joint), learner._own_actions(joint.clone()))
    # Sequences [rows, seq_len, dim]:
    joint = torch.randn(n_rows, 4, joint.shape[-1])
    own = torch.randn(n_rows, 4, learner.action_space.n)
    assert torch.equal(learner._own_actions(learner._insert_actions(joint, own)), own)


def test_off_policy_learners_per_group():
    """A group can get its own learner (here MATD3 next to MADDPG)."""
    torch.manual_seed(0)
    np.random.seed(0)
    env = TupleToDict(ContinuousGame())
    spec = MultiAgentSpec.from_env(env)
    other = MATD3(spec, "agent_1", **off_policy_nets())
    agent = OffPolicyWrapper(spec, learners={"agent_1": other}, **off_policy_nets())
    assert isinstance(agent.learners["agent_0"], MADDPG)
    buffer = ReplayBufferMA(spec, capacity=500)
    run_off_policy(env, agent, buffer, n_steps=60)
    # Unknown groups in learners raise:
    try:
        OffPolicyWrapper(spec, learners={"agent_9": other}, **off_policy_nets())
    except ValueError as error:
        assert "agent_9" in str(error)
    else:
        raise AssertionError("an unknown group in learners was ignored")


class BoxTinyEnv(TinyEnv):
    """TinyEnv with Box actions."""

    action_space = gymnasium.spaces.Box(-1, 1, (2,), np.float32)

    def step(self, action):
        _, _, terminated, truncated, info = super().step(0)
        reward = -float(np.abs(action).sum())
        return self._obs(), reward, terminated, truncated, info


def run_single_off_policy(
    cls, env_class, rec=False, n_steps=120, batch_size=16, start=32
):
    torch.manual_seed(0)
    np.random.seed(0)
    env = env_class()
    spec = EnvSpec.from_env(env)
    agent = cls(spec, **off_policy_nets(rec, rec))
    if getattr(agent, "noise", None) is not None:
        agent.noise.seed(0)
    if rec:
        buffer = RecReplayBuffer(spec, capacity=1000, sequence_length=4)
    else:
        buffer = ReplayBuffer(spec, capacity=1000)
    obs, _ = env.reset(seed=0)
    h_actor, _ = agent.reset()
    taken = []
    for step in range(n_steps):
        action, next_h_actor = agent.act(obs, hidden=h_actor)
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
            **({"hidden_actor": h_actor} if rec else {}),
        )
        taken.append(np.asarray(action).reshape(-1))
        obs, h_actor = next_obs, next_h_actor
        if terminal or truncated:
            obs, _ = env.reset()
            h_actor, _ = agent.reset()
        if step >= start:
            agent.update(buffer.sample(batch_size))
    return np.stack(taken), [p.detach().clone() for p in agent.actor.parameters()]


def run_one_agent_off_policy(
    learner, env_class, rec=False, n_steps=120, batch_size=16, start=32
):
    torch.manual_seed(0)
    np.random.seed(0)
    env = env_class()
    spec = MultiAgentSpec.build(
        {"solo": env.observation_space},
        {"solo": env.action_space},
        centralized_critic=False,
    )
    agent = OffPolicyWrapper(spec, learner=learner, **off_policy_nets(rec, rec))
    solo = agent.learners["solo"]
    if getattr(solo, "noise", None) is not None:
        solo.noise[0].seed(0)
    if rec:
        buffer = RecReplayBufferMA(spec, capacity=1000, sequence_length=4)
    else:
        buffer = ReplayBufferMA(spec, capacity=1000)
    obs, _ = env.reset(seed=0)
    h_actor, _ = agent.reset()
    taken = []
    for step in range(n_steps):
        actions, next_h_actor = agent.act({"solo": obs}, hidden=h_actor)
        env_action = agent.transform_action_for_env(actions)["solo"]
        next_obs, reward, terminal, truncated, _ = env.step(env_action)
        buffer.push(
            {"solo": obs},
            actions,
            {"solo": reward},
            {"solo": next_obs},
            {"solo": terminal},
            {"solo": truncated},
            **({"hidden_actor": h_actor} if rec else {}),
        )
        taken.append(np.asarray(actions["solo"]).reshape(-1))
        obs, h_actor = next_obs, next_h_actor
        if terminal or truncated:
            obs, _ = env.reset()
            h_actor, _ = agent.reset()
        if step >= start:
            agent.update(buffer.sample(batch_size))
    return np.stack(taken), [p.detach().clone() for p in solo.actor.parameters()]


def test_off_policy_act_tensor():
    """
    act_tensor takes N steps of each group at once (rows step by step, the
    group's agents in order): greedy actions match act step by step, the
    exploration noise is a draw per row (MADDPG, MATD3), and a row count that
    is not a multiple of the group's size raises.
    """
    from rl_agents.multi_agent.maddpg import DEVICE
    from rl_agents.multi_agent.multi_agent_utils import group_observations

    torch.manual_seed(0)
    env = TupleToDict(ContinuousGame())
    spec = MultiAgentSpec.from_env(env, parameter_sharing=True)
    group = next(iter(spec.groups))
    rng = np.random.default_rng(0)
    steps = [
        {a: rng.uniform(-1, 1, 3).astype(np.float32) for a in spec.agents}
        for _ in range(3)
    ]
    stacked = {
        g: torch.as_tensor(
            np.concatenate([group_observations(spec, o)[g] for o in steps]),
            device=DEVICE,
        )
        for g in spec.groups
    }
    for name, learner in OFF_POLICY_LEARNERS.items():
        agent = OffPolicyWrapper(spec, learner=learner, **off_policy_nets())
        greedy, _ = agent.act_tensor(stacked, explore=False)
        assert greedy[group].shape == (6, 2), name
        one_by_one = np.concatenate(
            [
                group_values(spec, agent.act(o, explore=False)[0], "action")[group]
                for o in steps
            ]
        )
        assert np.allclose(greedy[group].cpu().numpy(), one_by_one, atol=1e-6), name
        # The same observation for every step: each row gets its own noise:
        same = {g: v[:2].repeat(3, 1) for g, v in stacked.items()}
        noisy, _ = agent.act_tensor(same, explore=True)
        rows = noisy[group].reshape(3, 2, 2)
        assert not torch.allclose(rows[0], rows[1]), name
        assert (noisy[group].abs() <= 1 + 1e-6).all(), name
        try:
            agent.learners[group].act_tensor(stacked[group][:5])
        except ValueError as error:
            assert "rows" in str(error), name
        else:
            raise AssertionError(f"no error for 5 rows: {name}")


def test_off_policy_drift_guard():
    """
    One agent without a centralized critic is DDPG / TD3 / SAC: the same
    seeded run gives the same actions and actor weights (discrete relaxed and
    Box actions, with seeded exploration noise; feedforward, and recurrent
    with RecReplayBuffer / RecReplayBufferMA). If this fails after a change
    to DDPG, TD3 or SAC, MADDPG / MATD3 / MASAC need the same change.
    """
    for (single, multi), env_class, rec in itertools.product(
        [(DDPG, MADDPG), (TD3, MATD3), (SAC, MASAC)],
        [TinyEnv, BoxTinyEnv],
        [False, True],
    ):
        case = (single.__name__, env_class.__name__, f"rec={rec}")
        actions_1, params_1 = run_single_off_policy(single, env_class, rec)
        actions_2, params_2 = run_one_agent_off_policy(multi, env_class, rec)
        assert np.allclose(actions_1, actions_2, atol=1e-6), case
        for p_1, p_2 in zip(params_1, params_2):
            assert torch.allclose(p_1, p_2, atol=1e-6), case


def test_check_multi_agent():
    """
    check_multi_agent passes for the library's learners (on- and off-policy,
    feedforward and recurrent, with and without parameter sharing and
    centralized critic) and leaves them unchanged.
    """
    games = {
        "climbing": lambda: create_climbing_game(ep_length=10),
        "continuous": lambda: ContinuousGame(ep_length=10),
    }
    configs = [(False, True), (True, False)]
    cases = [
        (learner, "climbing", sharing, centralized, nets(rec))
        for learner in LEARNERS.values()
        for (sharing, centralized), rec in itertools.product(configs, [False, True])
    ] + [
        (learner, game, sharing, centralized, off_policy_nets(*recs))
        for learner in OFF_POLICY_LEARNERS.values()
        for game in games
        for (sharing, centralized), recs in itertools.product(
            configs, [(False, False), (True, True), (True, False)]
        )
    ]
    for learner, game, sharing, centralized, kwargs in cases:
        rec = kwargs["actor_kwargs"]["rec"], kwargs["critic_kwargs"]["rec"]
        case = (learner.__name__, game, sharing, centralized, rec)
        torch.manual_seed(0)
        env = TupleToDict(games[game]())
        spec = MultiAgentSpec.from_env(
            env, parameter_sharing=sharing, centralized_critic=centralized
        )
        wrapper_class = OnPolicyWrapper if learner in LEARNERS.values() else OffPolicyWrapper
        agent = wrapper_class(spec, learner=learner, **kwargs)
        before = {
            g: [p.detach().clone() for p in l.actor.parameters()]
            for g, l in agent.learners.items()
        }
        summary = check_multi_agent(agent.spec, agent.learners, n_steps=40)
        assert summary["on_policy"] == (learner in LEARNERS.values()), case
        for group, learner_ in agent.learners.items():
            assert summary[group]["rec_actor"] == rec[0], case
            assert all(
                torch.equal(p, q) for p, q in zip(before[group], learner_.actor.parameters())
            ), case


class ShortActions(MADDPG):
    """A learner whose actions miss their last dimensions."""

    def act(self, *args, **kwargs):
        actions, hidden = super().act(*args, **kwargs)
        return actions[:, :1], hidden


class OldTargetActions(MADDPG):
    """A learner with the old target_actions(next_observations)."""

    def target_actions(self, next_observations):
        with torch.no_grad():
            return self.actor_target.act(next_observations)[0]


def test_check_multi_agent_errors():
    """
    check_multi_agent names the problem: networks shared between groups,
    actions of the wrong shape, target_actions not taking the batch, a
    missing group, on- and off-policy learners mixed.
    """
    env = TupleToDict(ContinuousGame())
    spec = MultiAgentSpec.from_env(env)

    def learners(**classes):
        return {
            g: classes.get(g, MADDPG)(spec, g, **off_policy_nets()) for g in spec.groups
        }

    shared = learners()
    shared["agent_1"].actor.torso = shared["agent_0"].actor.torso
    cases = [
        (shared, "share parameters"),
        (learners(agent_1=ShortActions), "shape"),
        (learners(agent_1=OldTargetActions), "target_actions"),
        ({"agent_0": MADDPG(spec, "agent_0", **off_policy_nets())}, "missing"),
        (
            {
                "agent_0": MAPPO(spec, "agent_0", **nets()),
                "agent_1": MADDPG(spec, "agent_1", **off_policy_nets()),
            },
            "mix",
        ),
    ]
    for learners_, message in cases:
        try:
            check_multi_agent(spec, learners_, n_steps=40)
        except AgentCheckError as error:
            assert message in str(error), (message, str(error))
        else:
            raise AssertionError(f"no error: {message}")


def test_multi_agent_runners():
    """
    Short runs of OnPolicyRunnerMA (MAPPO, MAA2C on the climbing game) and
    OffPolicyRunnerMA (MADDPG, MATD3, MASAC on the continuous game),
    feedforward and recurrent, with parameter sharing and a centralized
    critic: episode returns (mean over agents, and per agent), evaluations
    and finite update infos; the learners pass check_multi_agent.
    """
    spec_kwargs = {"parameter_sharing": True, "centralized_critic": True}
    for learner, rec in itertools.product(LEARNERS.values(), [False, True]):
        case = (learner.__name__, rec)
        runner = OnPolicyRunnerMA(
            lambda: TupleToDict(create_climbing_game(ep_length=10)),
            n_train_steps=100,
            learner=learner,
            spec_kwargs=spec_kwargs,
            agent_kwargs=nets(rec),
            buffer_kwargs={"gamma": 0.9, "sequence_length": 4},
            rollout_length=32,
            n_eval_episodes=1,
            n_eval_points=2,
            show_progress=False,
        )
        out = runner.run_train()
        assert len(out["train_returns"]) == 10, case
        assert len(out["eval_returns"]) == 2, case
        assert np.all(np.isfinite(out["eval_returns"])), case
        returns = np.array([out["agent_returns"][a] for a in runner.spec.agents])
        assert np.allclose(returns.mean(0), out["train_returns"]), case
        check_finite(out["infos"], case)
        assert all(r == rec for r in runner.agent.recurrent.values()), case
        check_multi_agent(runner.spec, runner.agent.learners, n_steps=40)

    for learner, rec in itertools.product(OFF_POLICY_LEARNERS.values(), [False, True]):
        case = (learner.__name__, rec)
        runner = OffPolicyRunnerMA(
            lambda: TupleToDict(ContinuousGame(ep_length=10)),
            n_train_steps=100,
            learner=learner,
            spec_kwargs=spec_kwargs,
            agent_kwargs=off_policy_nets(rec, rec),
            buffer_kwargs={"capacity": 500, "sequence_length": 4},
            batch_size=16,
            learning_starts=40,
            updates_per_step=2,
            n_eval_episodes=1,
            n_eval_points=2,
            show_progress=False,
        )
        expected = RecReplayBufferMA if rec else ReplayBufferMA
        assert isinstance(runner.buffer, expected), case
        out = runner.run_train()
        assert len(out["train_returns"]) == 10, case
        assert len(out["eval_returns"]) == 2, case
        check_finite(out["infos"], case)
        check_multi_agent(runner.spec, runner.agent.learners, n_steps=40)


def test_off_policy_runner_reproducible():
    """
    Two seeded OffPolicyRunnerMA runs (MATD3: exploration noise per agent and
    target policy smoothing) give the same returns and actor weights.
    """

    def run():
        runner = OffPolicyRunnerMA(
            lambda: TupleToDict(ContinuousGame(ep_length=10)),
            n_train_steps=80,
            learner=MATD3,
            agent_kwargs=off_policy_nets(),
            buffer_kwargs={"capacity": 500},
            batch_size=16,
            learning_starts=30,
            train_seed=3,
            show_progress=False,
        )
        out = runner.run_train()
        params = [
            p.detach().clone()
            for learner in runner.agent.learners.values()
            for p in learner.actor.parameters()
        ]
        return out["train_returns"], params

    returns_1, params_1 = run()
    returns_2, params_2 = run()
    assert np.array_equal(returns_1, returns_2)
    assert all(torch.equal(p, q) for p, q in zip(params_1, params_2))


class DropsAgent(TupleToDict):
    """A TupleToDict env whose observations lose agent_1 after the first step."""

    def step(self, actions):
        observations, *rest = super().step(actions)
        observations.pop("agent_1")
        return (observations, *rest)


def test_multi_agent_runner_missing_agent():
    """An agent missing from the env's dicts raises, pointing to black_death."""
    runner = OffPolicyRunnerMA(
        lambda: DropsAgent(ContinuousGame()),
        n_train_steps=5,
        agent_kwargs=off_policy_nets(),
        show_progress=False,
    )
    try:
        runner.run_train()
    except ValueError as error:
        assert "black_death" in str(error) and "agent_1" in str(error)
    else:
        raise AssertionError("no error for a missing agent")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("All multi-agent tests passed.")
