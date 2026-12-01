"""
End-to-end runs of the runners on real gymnasium environments with time
limits (CartPole-v1, Pendulum-v1), so truncation is exercised.

By default it only checks that every algorithm trains and evaluates without
errors (a few minutes on CPU). With --learn (or RL_AGENTS_LEARN=1) it also
runs longer trainings and checks that PPO, A2C, TD3 and SAC learn.

Run with `python tests/test_runners.py [--learn]` or `pytest tests/test_runners.py`.
"""

import os
import sys

import gymnasium
import numpy as np

from rl_agents.runners.base_runner import Runner
from rl_agents.runners.off_runner import OffPolicyRunner

LEARN = "--learn" in sys.argv or os.environ.get("RL_AGENTS_LEARN") == "1"


def cartpole():
    return gymnasium.make("CartPole-v1")


def pendulum():
    return gymnasium.make("Pendulum-v1")


def check_output(output, case, n_eval_episodes):
    train = np.asarray(output["train_returns"], dtype=np.float64)
    assert len(train) > 0 and np.all(np.isfinite(train)), case
    if n_eval_episodes > 0:
        evals = np.asarray(output["eval_returns"], dtype=np.float64)
        assert len(evals) > 0 and np.all(np.isfinite(evals)), case


def run(runner_class, make_env, algo, rec, n_train_steps, batch_size, **kwargs):
    agent_kwargs = {
        "actor_kwargs": {"rec": rec},
        "critic_kwargs": {"rec": rec},
        **kwargs,
    }
    print(f"Testing {runner_class.__name__} {algo} rec={rec} on {make_env.__name__}")
    if rec and runner_class is Runner:
        # Fixed length sequences keep enough sequences for the PPO minibatches:
        agent_kwargs["sequence_length"] = 16
    runner = runner_class(
        make_env,
        n_train_steps=n_train_steps,
        algo=algo,
        n_eval_episodes=2,
        n_eval_points=4,
        batch_size=batch_size,
        agent_kwargs=agent_kwargs,
    )
    output = runner.run_train()
    check_output(output, (algo, make_env.__name__, rec), runner.n_eval_episodes)
    return output


def test_on_policy_runner():
    """PPO and A2C on CartPole, feedforward and recurrent."""
    for algo in ["ppo", "a2c"]:
        for rec in [False, True]:
            run(Runner, cartpole, algo, rec, n_train_steps=1500, batch_size=256)


def test_off_policy_runner():
    """DDPG, TD3 and SAC on Pendulum and on CartPole (relaxed actions)."""
    for algo in ["ddpg", "td3", "sac"]:
        for rec in [False, True]:
            run(OffPolicyRunner, pendulum, algo, rec, n_train_steps=600, batch_size=64)
    for algo in ["ddpg", "td3", "sac"]:
        for rec in [False, True]:
            run(OffPolicyRunner, cartpole, algo, rec, n_train_steps=600, batch_size=64)


def test_off_policy_reproducible():
    """
    Two runs with the same train_seed give the same returns, also for DDPG
    and TD3, whose exploration noise has its own generator (seeded by the
    runner).
    """
    for algo in ["ddpg", "td3"]:
        first, second = [
            run(OffPolicyRunner, pendulum, algo, False, n_train_steps=400, batch_size=64)
            for _ in range(2)
        ]
        assert first["train_returns"] == second["train_returns"], algo


def recent_return(output, n=10):
    return float(np.mean(output["train_returns"][-n:]))


def test_learning():
    """
    Longer runs that should learn (only with --learn / RL_AGENTS_LEARN=1).
    Thresholds are loose; a failure is worth a look, not proof of a bug.
    """
    if not LEARN:
        print("skipped test_learning (run with --learn or RL_AGENTS_LEARN=1)")
        return
    results = {}
    # A2C does one update per batch, so it gets smaller batches:
    for algo, batch_size, threshold in [("ppo", 1024, 150.0), ("a2c", 128, 80.0)]:
        output = run(
            Runner,
            cartpole,
            algo,
            False,
            n_train_steps=50_000,
            batch_size=batch_size,
            gamma=0.99,
            gae=True,
            gae_lmb=0.95,
        )
        results[f"{algo} CartPole"] = (recent_return(output), threshold)
    for algo in ["ddpg", "td3", "sac"]:
        output = run(
            OffPolicyRunner, pendulum, algo, False, n_train_steps=15_000, batch_size=256
        )
        results[f"{algo} Pendulum"] = (recent_return(output), -600.0)

    for name, (value, threshold) in results.items():
        print(
            f"{name}: mean return of the last 10 episodes {value:.1f} (want > {threshold})"
        )
    failed = [
        name for name, (value, threshold) in results.items() if value <= threshold
    ]
    assert not failed, f"did not learn: {failed}"


if __name__ == "__main__":
    test_on_policy_runner()
    print("ok  test_on_policy_runner")
    test_off_policy_runner()
    print("ok  test_off_policy_runner")
    test_off_policy_reproducible()
    print("ok  test_off_policy_reproducible")
    test_learning()
    print("All runner tests passed.")
