import time

import numpy as np
import torch
from tqdm.auto import tqdm

from rl_agents.buffers.sequence_buffer import SequenceReplayBuffer
from rl_agents.common.env_spec import EnvSpec
from rl_agents.common.utils import get_space_type
from rl_agents.model_based.dreamer import Dreamer
from rl_agents.runners.run_utils import seed_everything


def agent_action(env_action, action_space):
    """
    An env action (e.g. a random one, action_space.sample()) in the agents'
    format: one-hot for Discrete and each MultiDiscrete part, 0/1 for
    MultiBinary, the values for Box (the inverse of action_to_env).
    """
    space_type = get_space_type(action_space)
    if space_type == "Discrete":
        return np.eye(action_space.n, dtype=np.float32)[int(env_action)]
    if space_type == "MultiDiscrete":
        nvec = np.asarray(action_space.nvec).reshape(-1)
        index = np.asarray(env_action).reshape(-1)
        return np.concatenate(
            [np.eye(n, dtype=np.float32)[i] for n, i in zip(nvec, index)]
        )
    if space_type in ("MultiBinary", "Box"):
        return np.asarray(env_action, dtype=np.float32).reshape(-1)
    raise NotImplementedError(f"{space_type} action spaces are not supported.")


class DreamerRunner:
    """
    Trains Dreamer on make_env() (a single env), as the dreamer_from_zero_v2
    notebook: random actions for seed_steps (the latent still follows the
    episode, with the random action as the previous action), then the
    agent's; every train_every env steps (from seed_steps on),
    updates_per_train updates on batch_size chunks of batch_length steps of a
    SequenceReplayBuffer; every eval_every steps, n_eval_episodes greedy
    episodes.

    agent_kwargs go to Dreamer (discrete_grad, continuous_dist, sizes,
    learning rates, ...).
    """

    def __init__(
        self,
        make_env,
        n_train_steps,
        agent_kwargs=None,
        buffer_capacity=int(1e6),
        n_eval_episodes=1,
        eval_every=10_000,
        train_seed=42,
        eval_seed=101,
        batch_size=50,
        batch_length=50,
        seed_steps=5_000,
        train_every=500,
        updates_per_train=100,
        show_progress=True,
    ):
        self.make_env = make_env
        self.n_train_steps = n_train_steps
        self.agent_kwargs = dict(agent_kwargs or {})
        self.buffer_capacity = buffer_capacity
        self.n_eval_episodes = n_eval_episodes
        self.eval_every = eval_every
        self.train_seed = train_seed
        self.eval_seed = eval_seed
        self.batch_size = batch_size
        self.batch_length = batch_length
        self.seed_steps = seed_steps
        self.train_every = train_every
        self.updates_per_train = updates_per_train
        self.show_progress = show_progress
        seed_everything(train_seed)
        self.agent, self.buffer = self.make_agent()

    def make_agent(self):
        """Builds Dreamer and its SequenceReplayBuffer."""
        env = self.make_env()
        spec = EnvSpec.from_env(env)
        env.close()
        agent = Dreamer(spec, **self.agent_kwargs)
        buffer = SequenceReplayBuffer(spec, capacity=self.buffer_capacity)
        return agent, buffer

    def run_eval(self):
        """Mean return of n_eval_episodes greedy episodes (explore=False)."""
        env = self.make_env()
        returns = []
        for episode in range(self.n_eval_episodes):
            obs, _ = env.reset(seed=self.eval_seed + 22 * episode)
            hidden, done, total = self.agent.reset(), False, 0.0
            while not done:
                action, hidden = self.agent.act(obs, hidden, explore=False)
                obs, reward, terminal, truncated, _ = env.step(
                    self.agent.transform_action_for_env(action)
                )
                done = terminal or truncated
                total += reward
            returns.append(total)
        env.close()
        return float(np.mean(returns))

    def run_train(self):
        """
        Trains for n_train_steps env steps. Returns the train returns and
        their steps, the evaluation returns and their steps, the update infos
        (with their step), the minutes and the agent.
        """
        env = self.make_env()
        env.action_space.seed(self.train_seed)
        agent, buffer = self.agent, self.buffer
        out = {
            "train_returns": [],
            "train_marks": [],
            "eval_returns": [],
            "eval_marks": [],
            "infos": [],
        }
        start = time.time()
        bar = tqdm(total=self.n_train_steps, desc="Training", disable=not self.show_progress)

        episode = 0
        obs, _ = env.reset(seed=self.train_seed)
        buffer.add(obs, is_first=True)
        hidden, ep_return = agent.reset(), 0.0
        for step in range(1, self.n_train_steps + 1):
            action, hidden = agent.act(obs, hidden, explore=True)
            if step <= self.seed_steps:
                # A random action; the latent follows the episode with it as
                # the previous action:
                action = agent_action(env.action_space.sample(), env.action_space)
                previous = torch.as_tensor(action, device=agent.device).unsqueeze(0)
                hidden = (hidden[0], hidden[1], previous)
            obs, reward, terminal, truncated, _ = env.step(
                agent.transform_action_for_env(action)
            )
            buffer.add(obs, action, reward, is_terminal=terminal)
            ep_return += reward

            if terminal or truncated:
                out["train_returns"].append(ep_return)
                out["train_marks"].append(step)
                episode += 1
                obs, _ = env.reset(seed=self.train_seed + 101 * episode)
                buffer.add(obs, is_first=True)
                hidden, ep_return = agent.reset(), 0.0

            # ######################## Training ######################## #
            if step >= self.seed_steps and step % self.train_every == 0:
                for _ in range(self.updates_per_train):
                    info = agent.update(buffer.sample(self.batch_size, self.batch_length))
                out["infos"].append({"step": step, **info})

            # ####################### Evaluation ####################### #
            if self.n_eval_episodes > 0 and step % self.eval_every == 0:
                eval_return = self.run_eval()
                out["eval_returns"].append(eval_return)
                out["eval_marks"].append(step)
                recent = np.mean(out["train_returns"][-20:]) if out["train_returns"] else 0.0
                bar.set_postfix(
                    {"Eval_Return": f"{eval_return:.2f}", "Recent_Train": f"{recent:.2f}"}
                )
            bar.update()
        bar.close()
        env.close()
        out["minutes"] = (time.time() - start) / 60
        out["agent"] = agent
        return out
