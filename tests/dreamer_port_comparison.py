"""
The library's Dreamer (rl_agents.model_based.dreamer) on the discrete setup
of the dreamer_from_zero_v2 notebook, next to the notebook's results:
CartPole-v1 50k steps (5 seeds, 5 evaluation episodes) and Acrobot-v1 100k
steps (3 seeds, 10 evaluation episodes), the actor options relaxed, st and
reinforce, no return normalization. Same agent and runner settings as the
notebook; final = mean of the last 3 evaluations, auc = mean of all.

Run from the repo root: python dreamer_port_comparison.py [--jobs 4]
Results are saved per run in results/dreamer_port/ (rerunning skips them).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

RESULTS = "results/dreamer_port"
AGENT_KWARGS = {
    "stoch_size": 30,
    "deter_size": 200,
    "hidden_size": 200,
    "embed_size": 256,
    "model_lr": 6e-4,
    "actor_lr": 8e-5,
    "critic_lr": 8e-5,
    "use_continue": True,
    "gamma": 0.99,
    "horizon": 15,
    "temperature": 1.0,
    "actor_entropy": 1e-3,
}
RUNNER_KWARGS = {
    "eval_every": 2_500,
    "batch_size": 16,
    "batch_length": 50,
    "seed_steps": 2_500,
    "train_every": 50,
    "updates_per_train": 25,
}
ENVS = {
    "CartPole-v1": {"n_train_steps": 50_000, "n_eval_episodes": 5, "seeds": 5},
    "Acrobot-v1": {"n_train_steps": 100_000, "n_eval_episodes": 10, "seeds": 3},
}
OPTIONS = ["relaxed", "st", "reinforce"]

# The notebook's table (final mean / std, auc mean / std), for reference:
NOTEBOOK = {
    ("Acrobot-v1", "reinforce"): (-80.9, 3.7, -93.8, 1.3),
    ("Acrobot-v1", "relaxed"): (-77.9, 1.5, -92.2, 0.8),
    ("Acrobot-v1", "st"): (-81.6, 0.9, -93.3, 0.2),
    ("CartPole-v1", "reinforce"): (243.5, 102.1, 242.0, 32.8),
    ("CartPole-v1", "relaxed"): (334.0, 79.6, 259.8, 54.9),
    ("CartPole-v1", "st"): (360.8, 141.3, 279.6, 41.4),
}


def run_one(args):
    env_name, option, seed = args
    path = os.path.join(RESULTS, f"{env_name}_{option}_s{seed}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    import gymnasium
    import torch

    from rl_agents.runners.dreamer_runner import DreamerRunner

    torch.set_num_threads(1)
    settings = ENVS[env_name]
    runner = DreamerRunner(
        lambda: gymnasium.make(env_name),
        n_train_steps=settings["n_train_steps"],
        n_eval_episodes=settings["n_eval_episodes"],
        agent_kwargs={**AGENT_KWARGS, "discrete_grad": option},
        train_seed=seed,
        show_progress=True,
        **RUNNER_KWARGS,
    )
    out = runner.run_train()
    result = {
        "env": env_name,
        "option": option,
        "seed": seed,
        "eval_returns": out["eval_returns"],
        "minutes": out["minutes"],
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    tasks = [
        (env_name, option, seed)
        for env_name, settings in ENVS.items()
        for option in OPTIONS
        for seed in range(settings["seeds"])
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run_one, tasks))

    import pandas as pd

    rows = []
    for r in results:
        evals = np.array(r["eval_returns"])
        rows.append(
            {
                "env": r["env"],
                "option": r["option"],
                "final": evals[-3:].mean(),
                "auc": evals.mean(),
                "minutes": r["minutes"],
            }
        )
    table = (
        pd.DataFrame(rows)
        .groupby(["env", "option"])[["final", "auc", "minutes"]]
        .agg(["mean", "std", "count"])
        .round(1)
    )
    print("Library:")
    print(table.to_string())
    print("\nNotebook (final mean, std, auc mean, std):")
    for key, values in NOTEBOOK.items():
        print(f"  {key[0]:12s} {key[1]:10s} {values}")


if __name__ == "__main__":
    main()
