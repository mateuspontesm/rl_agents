"""
DDPG and TD3 on Pendulum-v1: the new default exploration noise
(NormalNoise, sigma=0.1 of the half-range: std 0.2) against the old defaults
(DDPG: unit-std Gaussian = NormalNoise(sigma=0.5) on Pendulum's [-2, 2];
TD3: OUNoise()). 15k steps, 3 seeds each.

Run from the repo root: python noise_comparison.py [--jobs 4] [--steps 15000] [--seeds 3]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import gymnasium
import numpy as np


def pendulum():
    return gymnasium.make("Pendulum-v1")


def make_noise(name, space):
    from rl_agents.common.noises import NormalNoise, OUNoise

    if name == "new: normal 0.1":
        return NormalNoise(space, sigma=0.1)
    if name == "old: normal std 1":
        return NormalNoise(space, sigma=0.5)
    return OUNoise(space)


def one_run(args):
    algo, noise_name, seed, steps = args
    import torch

    from rl_agents.runners.off_runner import OffPolicyRunner

    torch.set_num_threads(1)
    space = pendulum().action_space
    noise = make_noise(noise_name, space)
    noise.seed(seed)
    runner = OffPolicyRunner(
        pendulum,
        n_train_steps=steps,
        algo=algo,
        n_eval_episodes=5,
        n_eval_points=5,
        batch_size=256,
        train_seed=seed,
        agent_kwargs={"noise": noise},
    )
    out = runner.run_train()
    train = np.asarray(out["train_returns"], dtype=float)
    return {
        "algo": algo,
        "noise": noise_name,
        "seed": seed,
        "last10_train": float(train[-10:].mean()),
        "auc_train": float(train.mean()),
        "final_eval": float(out["eval_returns"][-1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=15_000)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    configs = [
        ("ddpg", "new: normal 0.1"),
        ("ddpg", "old: normal std 1"),
        ("td3", "new: normal 0.1"),
        ("td3", "old: OU"),
    ]
    tasks = [
        (algo, noise, seed, args.steps)
        for algo, noise in configs
        for seed in range(args.seeds)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(one_run, tasks))

    import pandas as pd

    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    summary = df.groupby(["algo", "noise"])[
        ["last10_train", "auc_train", "final_eval"]
    ].agg(["mean", "std"])
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
