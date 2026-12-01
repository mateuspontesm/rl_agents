"""
Tests of MBPO (model_based/mbpo.py), its model buffer and runner:
executed actions, batch concatenation, rollouts (termination_fn with the
episode step, time-limit truncation, the learned done head), the mixed
real/model updates, argument errors, and short runs of the runner with SAC,
TD3 and DDPG. With --learn (or RL_AGENTS_LEARN=1), a learning check on
Pendulum (MBPO-SAC within a few thousand steps).

Needs torch. Run with `python tests/test_model_based.py [--learn]` or pytest.
"""

import os
import sys

import gymnasium
import numpy as np
import torch

from rl_agents.buffers.model_buffer import ModelReplayBuffer
from rl_agents.buffers.replay_buffer import ReplayBuffer
from rl_agents.common.env_spec import EnvSpec
from rl_agents.common.noises import OUNoise
from rl_agents.common.transitions import concat_batches
from rl_agents.model_based.mbpo import MBPO, executed_action
from rl_agents.runners.model_based_runner import ModelBasedRunner
from rl_agents.single_agent.ddpg import DDPG
from rl_agents.single_agent.sac import SAC
from rl_agents.single_agent.td3 import TD3

LEARN = "--learn" in sys.argv or os.environ.get("RL_AGENTS_LEARN") == "1"
OBS_SPACE = gymnasium.spaces.Box(-1, 1, (3,), np.float32)
BOX = gymnasium.spaces.Box(-2, 2, (2,), np.float32)
NETS = {"actor_kwargs": {"actor_width": 32}, "critic_kwargs": {"critic_width": 32}}
SMALL_MODEL = {"n_models": 3, "n_elites": 2, "width": 32, "n_layers": 2}


def filled_buffer(spec, n_steps=300, t=True, seed=0):
    """A replay buffer with random transitions (t: their episode step, < 20)."""
    rng = np.random.default_rng(seed)
    buffer = ReplayBuffer(spec, capacity=1000)
    for step in range(n_steps):
        action = spec.action_space.sample()
        if get_type(spec) == "Discrete":
            action = np.eye(spec.action_space.n, dtype=np.float32)[action]
        buffer.push(
            observation=rng.uniform(-1, 1, 3),
            action=action,
            reward=float(rng.normal()),
            next_observation=rng.uniform(-1, 1, 3),
            done=step % 20 == 19,
            terminal=False,
            **({"t": step % 20} if t else {}),
        )
    return buffer


def get_type(spec):
    return type(spec.action_space).__name__


def make_mbpo(action_space=BOX, agent_class=SAC, noise=None, **kwargs):
    torch.manual_seed(0)
    np.random.seed(0)
    spec = EnvSpec(OBS_SPACE, action_space)
    agent = agent_class(spec, noise=noise, **NETS)
    kwargs = {
        "rollout_batch_size": 64,
        "model_kwargs": SMALL_MODEL,
        "fit_kwargs": {"max_epochs": 5},
        **kwargs,
    }
    return MBPO(spec, agent, **kwargs), spec


def test_executed_action():
    """Hard one-hots for relaxed actions, 0/1 for MultiBinary, clipped Box values."""
    relaxed = torch.tensor([[0.2, 0.7, 0.1, 0.6, 0.4]])
    multi = gymnasium.spaces.MultiDiscrete([3, 2])
    assert torch.equal(
        executed_action(relaxed, multi), torch.tensor([[0.0, 1, 0, 1, 0]])
    )
    binary = gymnasium.spaces.MultiBinary(3)
    assert torch.equal(
        executed_action(torch.tensor([[0.2, 0.5, 0.9]]), binary),
        torch.tensor([[0.0, 1, 1]]),
    )
    box = torch.tensor([[3.0, -0.5]])
    assert torch.equal(executed_action(box, BOX), torch.tensor([[2.0, -0.5]]))


def test_concat_batches_and_model_buffer():
    """The model buffer's batches have the replay buffer's fields and concatenate."""
    spec = EnvSpec(OBS_SPACE, BOX)
    real = filled_buffer(spec).sample(8)
    model_buffer = ModelReplayBuffer(3, 2, capacity=50, gamma=0.99)
    model_buffer.add(
        torch.randn(70, 3),  # more rows than the capacity: the last 50 are kept
        torch.randn(70, 2),
        torch.randn(70, 1),
        torch.randn(70, 3),
        torch.zeros(70, 1),
        torch.zeros(70, 1),
    )
    assert len(model_buffer) == 50
    model = model_buffer.sample(24)
    assert torch.allclose(model.gammas, torch.full((24, 1), 0.99))
    try:
        concat_batches([real, model])  # real has t, model does not
    except ValueError as error:
        assert "t" in str(error)
    else:
        raise AssertionError("no error for a field in some batches only")
    real.t = None
    batch = concat_batches([real, model])
    assert batch.observations.shape == (32, 3) and batch.rewards.shape == (32, 1)
    assert torch.equal(batch.observations[:8], real.observations)


def test_rollout_ends():
    """
    termination_fn (with t) ends the branches; max_episode_steps truncates
    them (done, not terminal); without either, the branches run
    rollout_length steps.
    """
    # Always terminated: one step per branch, all terminal:
    mbpo, spec = make_mbpo(
        termination_fn=lambda obs, act, next_obs, t: np.ones(len(obs), bool),
        rollout_length=3,
    )
    buffer = filled_buffer(spec)
    mbpo.train_model(buffer)
    assert mbpo.rollout(buffer) == 64
    rows = mbpo.model_buffer.sample(500)
    assert (rows.terminals == 1).all() and (rows.dones == 1).all()

    # Never terminated, no time limit: rollout_length steps per branch:
    never = lambda obs, act, next_obs, t: np.zeros(len(obs), bool)
    mbpo, spec = make_mbpo(termination_fn=never, rollout_length=3)
    mbpo.train_model(buffer)
    assert mbpo.rollout(buffer) == 3 * 64
    assert (mbpo.model_buffer.sample(500).dones == 0).all()

    # Time limit: the starts have t < 20, so with max_episode_steps=20 a
    # branch from t runs min(3, 20 - t) steps, its last one truncated:
    mbpo, spec = make_mbpo(termination_fn=never, rollout_length=3, max_episode_steps=20)
    mbpo.train_model(buffer)
    n_added = mbpo.rollout(buffer)
    assert 64 < n_added < 3 * 64
    stored = {
        k: v[: len(mbpo.model_buffer)] for k, v in mbpo.model_buffer._storage.items()
    }
    assert (stored["terminals"] == 0).all() and (stored["dones"] == 1).any()

    # termination_fn gets t: terminate the branches at t >= 18:
    seen = []

    def by_time(obs, act, next_obs, t):
        seen.append(t.copy())
        return t[:, 0] >= 18

    mbpo, spec = make_mbpo(termination_fn=by_time, rollout_length=3)
    mbpo.train_model(buffer)
    mbpo.rollout(buffer)
    # The branches still running at the second step had t < 18 at the first:
    assert len(seen) >= 2 and (seen[1] < 19).all() and (seen[1] >= 1).all()


def test_learned_done_and_discrete_actions():
    """Without termination_fn, a learned done head; relaxed actions (TD3, DDPG)."""
    for agent_class in [TD3, DDPG]:
        mbpo, spec = make_mbpo(
            gymnasium.spaces.Discrete(3), agent_class, rollout_length=2
        )
        assert mbpo.model.binary_size == 1
        buffer = filled_buffer(spec)
        info = mbpo.train_model(buffer)
        assert len(info["elites"]) == 2
        assert mbpo.rollout(buffer) >= 64
        # The agent's own (relaxed) actions are stored:
        actions = mbpo.model_buffer.sample(100).actions
        assert torch.allclose(actions.sum(-1), torch.ones(100), atol=1e-5)


def test_agent_noise():
    """
    The rollouts use the agent's act_tensor: DDPG's exploration noise (the
    default NormalNoise, std 0.1 of the half-range: 0.2), a draw per branch,
    clipped to the bounds. OUNoise raises.
    """
    mbpo, spec = make_mbpo(BOX, DDPG, rollout_length=1)
    buffer = filled_buffer(spec)
    mbpo.train_model(buffer)
    mbpo.rollout(buffer)
    rows = mbpo.model_buffer.sample(64)
    with torch.no_grad():
        plain, _ = mbpo.agent.actor.act(rows.observations, explore=True)
    noise = rows.actions - plain
    assert 0.1 < noise.std() < 0.35, noise.std()
    assert (rows.actions.abs() <= 2 + 1e-6).all()
    try:
        make_mbpo(BOX, TD3, noise=OUNoise(BOX))
    except ValueError as error:
        assert "OUNoise" in str(error), str(error)
    else:
        raise AssertionError("no error for OUNoise")


def test_update_mixes_real_and_model():
    """real_ratio of the batch is real, the rest from the model buffer."""
    mbpo, spec = make_mbpo(real_ratio=0.25)
    buffer = filled_buffer(spec)
    seen = {}
    update = mbpo.agent.update
    mbpo.agent.update = lambda batch, **kw: seen.update(batch=batch) or update(batch)
    # Before any rollout: real transitions only:
    mbpo.update(buffer, batch_size=16)
    assert seen["batch"].observations.shape == (16, 3)
    mbpo.train_model(buffer)
    mbpo.rollout(buffer)
    info = mbpo.update(buffer, batch_size=16)
    assert seen["batch"].observations.shape == (16, 3)
    assert np.isfinite(np.mean(info["critic_loss"]))


def test_errors():
    spec = EnvSpec(OBS_SPACE, BOX)
    agent = SAC(spec, **NETS)
    image_spec = EnvSpec(gymnasium.spaces.Box(0, 255, (3, 8, 8), np.uint8), BOX)
    rec_agent = SAC(spec, actor_kwargs={"rec": True}, critic_kwargs={"rec": True})
    # An actor with its own action conversion for the env:
    custom_agent = SAC(spec, **NETS)
    custom_agent.actor.transform_action_for_env = lambda action: action
    for build, message in [
        (lambda: MBPO(image_spec, agent), "flat Box"),
        (lambda: MBPO(spec, rec_agent), "feedforward"),
        (lambda: MBPO(spec, SAC(spec, masking=True, **NETS)), "action masks"),
        (lambda: MBPO(spec, custom_agent), "transform_action_for_env"),
    ]:
        try:
            build()
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f"no error: {message}")
    # max_episode_steps without t in the buffer; gamma differing from the
    # buffer's; n-step buffers:
    mbpo, _ = make_mbpo(max_episode_steps=20)
    no_t = filled_buffer(spec, t=False)
    mbpo.train_model(no_t)
    for call, message in [
        (lambda: mbpo.rollout(no_t), "push t"),
        (lambda: make_mbpo(gamma=0.9)[0].train_model(no_t), "gamma"),
        (lambda: mbpo.train_model(ReplayBuffer(spec, n_step=3)), "n_step=1"),
    ]:
        try:
            call()
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f"no error: {message}")


def pendulum():
    return gymnasium.make("Pendulum-v1")


def cartpole():
    return gymnasium.make("CartPole-v1")


def test_runner():
    """Short runs: SAC and TD3 on Pendulum (time limit), DDPG on CartPole (learned done)."""
    for algo, make_env, max_steps in [
        ("sac", pendulum, 200),
        ("td3", pendulum, 200),
        ("ddpg", cartpole, 500),
    ]:
        runner = ModelBasedRunner(
            make_env,
            n_train_steps=600,
            algo=algo,
            agent_kwargs=NETS,
            mbpo_kwargs={
                "rollout_batch_size": 200,
                "model_kwargs": SMALL_MODEL,
                "fit_kwargs": {"max_epochs": 5},
            },
            max_episode_steps=max_steps,
            n_eval_episodes=1,
            n_eval_points=2,
            batch_size=32,
            learning_starts=300,
            model_train_freq=100,
            updates_per_step=2,
            buffer_capacity=2000,
        )
        out = runner.run_train()
        assert len(out["train_returns"]) > 0 and np.all(
            np.isfinite(out["train_returns"])
        )
        assert len(out["eval_returns"]) == 2, algo
        assert len(runner.mbpo.model_buffer) > 0, algo


def test_learning():
    """
    MBPO-SAC learns Pendulum within 5000 steps (only with --learn /
    RL_AGENTS_LEARN=1; MBPO reaches about -200 there in the paper's setting).
    """
    if not LEARN:
        print("skipped test_learning (run with --learn or RL_AGENTS_LEARN=1)")
        return
    runner = ModelBasedRunner(
        pendulum,
        n_train_steps=5_000,
        algo="sac",
        mbpo_kwargs={"rollout_batch_size": 10_000},
        max_episode_steps=200,
        n_eval_episodes=5,
        n_eval_points=10,
        learning_starts=1_000,
        model_train_freq=250,
        updates_per_step=10,
    )
    out = runner.run_train()
    final = np.mean(out["eval_returns"][-2:])
    print(f"MBPO-SAC Pendulum: last evaluations {out['eval_returns'][-2:]}")
    assert final > -600, final


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("All model-based tests passed.")
