"""
Tests of MAMBPO (model_based/mambpo.py) and its model buffer
(ModelReplayBufferMA): the model buffer's batches in ReplayBufferMA's layout,
the real steps read back from a ReplayBufferMA, rollouts (termination_fn
per agent or common, the time limit, the learned done head per agent), the
mixed real/model updates with MADDPG, MATD3 and MASAC (parameter sharing,
an env state, no centralized critic) and the argument errors.

Needs torch. Run with `python tests/test_mambpo.py` or pytest.
"""

import gymnasium
import numpy as np
import torch

from rl_agents.buffers.model_buffer import ModelReplayBufferMA
from rl_agents.buffers.multi_agent_buffers import ReplayBufferMA
from rl_agents.common.noises import OUNoise
from rl_agents.model_based.mambpo import MAMBPO
from rl_agents.multi_agent.maddpg import MADDPG
from rl_agents.multi_agent.masac import MASAC
from rl_agents.multi_agent.matd3 import MATD3
from rl_agents.multi_agent.multi_agent_utils import MultiAgentSpec, joint_actions
from rl_agents.multi_agent.wrappers import OffPolicyWrapper

NETS = {"actor_kwargs": {"actor_width": 32}, "critic_kwargs": {"critic_width": 32}}
SMALL_MODEL = {"n_models": 3, "n_elites": 2, "width": 32, "n_layers": 2}


class Rendezvous:
    """
    Agents on a plane that should meet: each sees its own position (2,);
    "box" moves by its Box action, "grid" by a Discrete(4) action (a step in
    one direction). Shared reward -distance; terminated when they meet,
    truncated after ep_length steps. The env state (state()) is both
    positions and the time, with_state.
    """

    def __init__(self, ep_length=20, with_state=False, n_grid=1):
        self.possible_agents = ["box"] + [f"grid_{i}" for i in range(n_grid)]
        self.ep_length = ep_length
        self.with_state = with_state
        self.rng = np.random.default_rng(0)
        if with_state:
            size = 2 * len(self.possible_agents) + 1
            self.state_space = gymnasium.spaces.Box(
                -np.inf, np.inf, (size,), np.float32
            )

    def observation_space(self, agent):
        return gymnasium.spaces.Box(-1, 1, (2,), np.float32)

    def action_space(self, agent):
        if agent == "box":
            return gymnasium.spaces.Box(-1, 1, (2,), np.float32)
        return gymnasium.spaces.Discrete(4)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.positions = {
            a: self.rng.uniform(-1, 1, 2).astype(np.float32)
            for a in self.possible_agents
        }
        return self._observations(), {a: {} for a in self.possible_agents}

    def state(self):
        parts = [self.positions[a] for a in self.possible_agents]
        return np.concatenate(parts + [np.array([self.t], np.float32)])

    def step(self, actions):
        moves = [np.array(m, np.float32) for m in [(1, 0), (-1, 0), (0, 1), (0, -1)]]
        for agent, action in actions.items():
            move = (
                np.asarray(action, np.float32) if agent == "box" else moves[int(action)]
            )
            self.positions[agent] = np.clip(self.positions[agent] + 0.2 * move, -1, 1)
        self.t += 1
        points = np.stack(list(self.positions.values()))
        distance = float(np.abs(points - points.mean(0)).sum())
        met = distance < 0.2
        truncated = self.t >= self.ep_length and not met
        agents = self.possible_agents
        return (
            self._observations(),
            {a: -distance for a in agents},
            {a: met for a in agents},
            {a: truncated for a in agents},
            {a: {} for a in agents},
        )

    def _observations(self):
        return {a: self.positions[a].copy() for a in self.possible_agents}


def fill(env, spec, agent, n_steps=200, seed=0):
    """A ReplayBufferMA of n_steps steps of the agent's exploring policy, with t."""
    buffer = ReplayBufferMA(spec, capacity=1000)
    with_state = spec.state_space is not None
    observations, _ = env.reset(seed=seed)
    state = env.state() if with_state else None
    t = 0
    for _ in range(n_steps):
        actions, _ = agent.act(observations)
        next_observations, rewards, terms, truncs, _ = env.step(
            agent.transform_action_for_env(actions)
        )
        next_state = env.state() if with_state else None
        buffer.push(
            observations,
            actions,
            rewards,
            next_observations,
            terms,
            truncs,
            state=state,
            next_state=next_state,
            t=t,
        )
        observations, state, t = next_observations, next_state, t + 1
        if any(terms.values()) or any(truncs.values()):
            observations, _ = env.reset()
            state = env.state() if with_state else None
            t = 0
    return buffer


def make(learner=MADDPG, env=None, spec_kwargs=None, **kwargs):
    """An env, its spec, an OffPolicyWrapper, a filled buffer and MAMBPO."""
    torch.manual_seed(0)
    np.random.seed(0)
    env = env or Rendezvous()
    spec = MultiAgentSpec.from_env(env, **(spec_kwargs or {}))
    agent = OffPolicyWrapper(spec, learner=learner, **NETS)
    buffer = fill(env, spec, agent)
    kwargs = {
        "rollout_batch_size": 64,
        "model_kwargs": SMALL_MODEL,
        "fit_kwargs": {"max_epochs": 5},
        **kwargs,
    }
    return spec, agent, buffer, MAMBPO(spec, agent, **kwargs)


def test_model_buffer_layout():
    """
    ModelReplayBufferMA's batches have ReplayBufferMA's layout: each group's
    rows are its agents' observations step by step, the joint actions rebuilt
    from the groups are the stored ones, and the critic sees the global state
    (observations concatenated) with the agent index.
    """
    env = Rendezvous(n_grid=2)
    spec = MultiAgentSpec.from_env(env, parameter_sharing=True, global_obs_id=True)
    buffer = ModelReplayBufferMA(spec, capacity=10, gamma=0.9)
    n = 7
    states = torch.arange(n * 6, dtype=torch.float32).reshape(n, 6)
    actions = torch.randn(n, 2 + 4 + 4)
    buffer.add(
        states,
        actions,
        torch.ones(n, 3),
        states + 100,
        torch.zeros(n, 3),
        torch.zeros(n, 3),
    )
    torch.manual_seed(0)
    batches = buffer.sample(5)
    assert set(batches) == set(spec.groups)
    grid = next(g for g, m in spec.groups.items() if len(m) == 2)
    grid_batch = batches[grid]
    assert grid_batch.observations.shape == (10, 2)
    # The two grid agents of a step are consecutive rows:
    first, second = grid_batch.observations[0::2], grid_batch.observations[1::2]
    assert torch.allclose(second - first, torch.full_like(first, 2.0))
    rebuilt = joint_actions(spec, {g: b.actions for g, b in batches.items()})
    stored = [r for r in actions.tolist()]
    for row in rebuilt.tolist():
        assert any(np.allclose(row, s, atol=1e-6) for s in stored)
    # Critic: the 6 observation values, then the 3-agent one-hot index:
    assert grid_batch.critic_observations.shape == (10, 9)
    assert torch.allclose(
        grid_batch.critic_observations[0::2, 6:], torch.tensor([0.0, 1, 0])
    )
    assert torch.allclose(
        grid_batch.next_critic_observations[:, :6] - 100,
        grid_batch.critic_observations[:, :6],
    )
    assert torch.allclose(grid_batch.gammas, torch.full((10, 1), 0.9))


def test_real_steps():
    """Steps read back from ReplayBufferMA: model states, joint actions, t."""
    spec, agent, buffer, mambpo = make()
    steps = np.array([0, 5, 9])
    real = mambpo.real_steps(buffer, steps)
    assert real["states"].shape == (3, 4) and real["actions"].shape == (3, 6)
    assert real["rewards"].shape == real["terminals"].shape == (3, 2)
    assert real["t"].shape == (3, 1)
    # The model state is the agents' observations in agent order:
    batches = buffer.sample_from_steps(steps)
    assert torch.allclose(real["states"][:, :2], batches["box"].observations)
    assert torch.allclose(real["states"][:, 2:], batches["grid_0"].observations)
    # With an env state (and a centralized critic) it is appended:
    spec, agent, buffer, mambpo = make(env=Rendezvous(with_state=True))
    assert mambpo.with_state and mambpo.state_dim == 4 + 5
    real = mambpo.real_steps(buffer, steps)
    assert torch.allclose(real["states"][:, -1:], real["t"])  # the state's time


def test_rollout_ends():
    """
    termination_fn ([N] or per agent) ends the branches at the first agent's
    termination; max_episode_steps truncates them (done, not terminal);
    without termination_fn, a learned done head per agent.
    """
    always = lambda s, a, ns, t: np.ones(len(s), bool)
    spec, agent, buffer, mambpo = make(termination_fn=always, rollout_length=3)
    mambpo.train_model(buffer)
    assert mambpo.rollout(buffer) == 64
    stored = {
        k: v[: len(mambpo.model_buffer)]
        for k, v in mambpo.model_buffer._storage.items()
    }
    assert (stored["terminals"] == 1).all() and (stored["dones"] == 1).all()

    # One agent terminates: the branch ends, the other agent is done only:
    first_only = lambda s, a, ns, t: np.stack(
        [np.ones(len(s), bool), np.zeros(len(s), bool)], 1
    )
    spec, agent, buffer, mambpo = make(termination_fn=first_only, rollout_length=3)
    mambpo.train_model(buffer)
    assert mambpo.rollout(buffer) == 64
    stored = {
        k: v[: len(mambpo.model_buffer)]
        for k, v in mambpo.model_buffer._storage.items()
    }
    assert (stored["terminals"][:, 0] == 1).all() and (
        stored["terminals"][:, 1] == 0
    ).all()
    assert (stored["dones"] == 1).all()

    # Never terminated; the time limit (t < 20 at the starts):
    never = lambda s, a, ns, t: np.zeros(len(s), bool)
    spec, agent, buffer, mambpo = make(termination_fn=never, rollout_length=3)
    mambpo.train_model(buffer)
    assert mambpo.rollout(buffer) == 3 * 64
    spec, agent, buffer, mambpo = make(
        termination_fn=never, rollout_length=3, max_episode_steps=20
    )
    mambpo.train_model(buffer)
    assert mambpo.rollout(buffer) <= 3 * 64

    # Learned done head, one output per agent:
    spec, agent, buffer, mambpo = make(rollout_length=2)
    assert mambpo.model.binary_size == 2
    info = mambpo.train_model(buffer)
    assert len(info["elites"]) == 2
    assert mambpo.rollout(buffer) >= 64


def test_updates():
    """
    Mixed real and model batches update MADDPG, MATD3 and MASAC (one group
    per agent, parameter sharing, an env state, no centralized critic).
    """
    never = lambda s, a, ns, t: np.zeros(len(s), bool)
    cases = [
        (MADDPG, Rendezvous(), {}),
        (MATD3, Rendezvous(n_grid=2), {"parameter_sharing": True}),
        (MASAC, Rendezvous(with_state=True), {"global_obs_id": True}),
        (MADDPG, Rendezvous(), {"centralized_critic": False}),
    ]
    for learner, env, spec_kwargs in cases:
        case = (learner.__name__, spec_kwargs)
        spec, agent, buffer, mambpo = make(
            learner,
            env,
            spec_kwargs,
            termination_fn=never,
            rollout_length=2,
            real_ratio=0.25,
        )
        # Before any rollout: real steps only:
        mambpo.update(buffer, batch_size=16)
        mambpo.train_model(buffer)
        mambpo.rollout(buffer)
        seen = {}
        update = agent.update
        agent.update = lambda batches: seen.update(b=batches) or update(batches)
        info = mambpo.update(buffer, batch_size=16)
        for group, members in spec.groups.items():
            assert seen["b"][group].observations.shape[0] == 16 * len(members), case
            loss = np.mean(info[group]["critic_loss"])
            assert np.isfinite(loss), case


def test_errors():
    env = Rendezvous()
    spec = MultiAgentSpec.from_env(env)
    for build, message in [
        (
            lambda: MAMBPO(spec, OffPolicyWrapper(spec, masking=True, **NETS)),
            "action masks",
        ),
        # OU noise on the Box agent (the Discrete one explores by sampling):
        (
            lambda: MAMBPO(
                spec,
                OffPolicyWrapper(
                    spec,
                    learners={"box": MATD3(spec, "box", noise=OUNoise, **NETS)},
                    **NETS,
                ),
            ),
            "OUNoise",
        ),
        (
            lambda: MAMBPO(
                spec,
                OffPolicyWrapper(
                    spec,
                    learners={
                        "box": MATD3(
                            spec,
                            "box",
                            actor_kwargs={"actor_width": 8, "rec": True},
                            critic_kwargs={"critic_width": 8},
                        )
                    },
                    **NETS,
                ),
            ),
            "feedforward",
        ),
    ]:
        try:
            build()
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f"no error: {message}")
    # Observations that are not flat (checked before the learners):
    image = MultiAgentSpec.build(
        {"a": gymnasium.spaces.Box(0, 255, (3, 8, 8), np.uint8)},
        {"a": gymnasium.spaces.Discrete(2)},
        centralized_critic=False,
    )
    try:
        MAMBPO(image, agent=None)
    except ValueError as error:
        assert "flat Box" in str(error)
    else:
        raise AssertionError("no error for image observations")
    # Gamma differing from the buffer's, n-step buffers, max_episode_steps
    # without t:
    spec, agent, buffer, mambpo = make(gamma=0.9)
    for call, message in [
        (lambda: mambpo.train_model(buffer), "gamma"),
        (lambda: make()[3].train_model(ReplayBufferMA(spec, n_step=3)), "n_step=1"),
    ]:
        try:
            call()
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f"no error: {message}")
    spec, agent, buffer, mambpo = make(max_episode_steps=20)
    no_t = ReplayBufferMA(spec, capacity=100)
    observations, _ = env.reset(seed=0)
    for _ in range(10):
        actions, _ = agent.act(observations)
        next_observations, rewards, terms, truncs, _ = env.step(
            agent.transform_action_for_env(actions)
        )
        no_t.push(observations, actions, rewards, next_observations, terms, truncs)
        observations = next_observations
    try:
        mambpo.rollout(no_t)
    except ValueError as error:
        assert "push t" in str(error)
    else:
        raise AssertionError("no error: max_episode_steps without t")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("All MAMBPO tests passed.")
