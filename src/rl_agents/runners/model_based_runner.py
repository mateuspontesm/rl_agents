from collections import deque

import numpy as np
from tqdm.auto import tqdm

from rl_agents.buffers.replay_buffer import ReplayBuffer
from rl_agents.common.env_spec import EnvSpec
from rl_agents.model_based.mbpo import MBPO
from rl_agents.runners.run_utils import seed_everything
from rl_agents.single_agent.ddpg import DDPG
from rl_agents.single_agent.sac import SAC
from rl_agents.single_agent.td3 import TD3


class ModelBasedRunner:
    """
    Trains MBPO around an off-policy agent (SAC, TD3 or DDPG) on a single
    environment: the agent acts in the env, the transitions go to a one-step
    replay buffer with their episode step t; after learning_starts steps,
    every model_train_freq steps the model is fit and rolled out, and every
    step the agent gets updates_per_step updates on mixed real and model
    batches (see MBPO). Optional periodic evaluation.

    agent_kwargs go to the agent and to the replay buffer (its gamma is the
    discount, also given to MBPO); mbpo_kwargs to MBPO (termination_fn,
    rollout_length, rollout_batch_size, real_ratio, model_kwargs, ...).
    max_episode_steps, if given, truncates the model branches as the env's
    time limit. buffer_capacity is the replay buffer's (MBPO fits the model
    on all of it).
    """

    def __init__(
        self,
        make_env,
        n_train_steps,
        algo="sac",
        agent_kwargs=None,
        mbpo_kwargs=None,
        max_episode_steps=None,
        n_eval_episodes=0,
        n_eval_points=100,
        train_seed=42,
        eval_seed=101,
        batch_size=256,
        learning_starts=5_000,
        model_train_freq=250,
        updates_per_step=20,
        buffer_capacity=int(1e6),
        train_window=20,
    ):
        self.make_env = make_env
        self.n_train_steps = n_train_steps
        self.algo = algo
        self.agent_kwargs = dict(agent_kwargs or {})
        self.mbpo_kwargs = dict(mbpo_kwargs or {})
        self.max_episode_steps = max_episode_steps
        self.n_eval_episodes = n_eval_episodes
        self.n_eval_points = n_eval_points
        self.train_seed = train_seed
        self.eval_seed = eval_seed
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.model_train_freq = model_train_freq
        self.updates_per_step = updates_per_step
        self.buffer_capacity = buffer_capacity
        self.train_window = train_window

        seed_everything(train_seed)
        self.agent, self.buffer, self.mbpo = self.make_agent()

    def make_agent(self):
        """Builds the agent, its one-step replay buffer and MBPO."""
        algo_map = {"ddpg": DDPG, "td3": TD3, "sac": SAC}
        if self.algo not in algo_map:
            raise ValueError(
                f"Unknown off-policy algorithm '{self.algo}', choose from {list(algo_map)}"
            )
        env = self.make_env()
        spec = EnvSpec.from_env(env)
        env.close()
        agent = algo_map[self.algo](spec, **self.agent_kwargs)
        # The exploration noise (DDPG / TD3) has its own generator, which
        # seed_everything does not reach: seed it too, so a run repeats:
        if getattr(agent, "noise", None) is not None:
            agent.noise.seed(self.train_seed)
        buffer_kwargs = {
            **self.agent_kwargs,
            "n_step": 1,
            "capacity": self.buffer_capacity,
        }
        buffer = ReplayBuffer(spec, **buffer_kwargs)
        mbpo = MBPO(
            spec,
            agent,
            max_episode_steps=self.max_episode_steps,
            gamma=buffer.gamma,
            **self.mbpo_kwargs,
        )
        return agent, buffer, mbpo

    def run_eval(self):
        """Mean return of n_eval_episodes greedy episodes (explore=False)."""
        env = self.make_env()
        returns = []
        for episode in range(self.n_eval_episodes):
            obs, _ = env.reset(seed=self.eval_seed + 22 * episode)
            done, total = False, 0.0
            while not done:
                action, _ = self.agent.act(obs, explore=False)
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
        their steps, the evaluation returns and their steps, the last model
        fit info and the agent.
        """
        env = self.make_env()
        agent, buffer, mbpo = self.agent, self.buffer, self.mbpo
        eval_every = (
            max(1, self.n_train_steps // self.n_eval_points)
            if self.n_eval_points > 0
            else 0
        )
        out = {
            "train_returns": [],
            "train_marks": [],
            "eval_returns": [],
            "eval_marks": [],
        }
        window = deque(maxlen=self.train_window)
        model_info, update_info = {}, {}
        last_eval = 0.0

        episode = 0
        obs, _ = env.reset(seed=self.train_seed)
        if hasattr(agent, "reset_noise"):  # DDPG / TD3
            agent.reset_noise()
        t, ep_return = 0, 0.0
        bar = tqdm(total=self.n_train_steps, desc="Training")
        for step in range(1, self.n_train_steps + 1):
            action, _ = agent.act(obs, explore=True)
            next_obs, reward, terminal, truncated, _ = env.step(
                agent.transform_action_for_env(action)
            )
            done = terminal or truncated
            buffer.push(
                observation=obs,
                action=action,
                reward=reward,
                next_observation=next_obs,
                done=done,
                terminal=terminal,
                t=t,
            )
            ep_return += reward
            obs, t = next_obs, t + 1
            if done:
                window.append(ep_return)
                out["train_returns"].append(ep_return)
                out["train_marks"].append(step)
                episode += 1
                obs, _ = env.reset(seed=self.train_seed + 101 * episode)
                if hasattr(agent, "reset_noise"):
                    agent.reset_noise()
                t, ep_return = 0, 0.0

            # ##################### Model and agent ##################### #
            if step >= self.learning_starts:
                if (step - self.learning_starts) % self.model_train_freq == 0:
                    model_info = mbpo.train_model(buffer)
                    mbpo.rollout(buffer)
                for _ in range(self.updates_per_step):
                    update_info = mbpo.update(buffer, self.batch_size)

            # ####################### Evaluation ####################### #
            if self.n_eval_episodes > 0 and eval_every > 0 and step % eval_every == 0:
                last_eval = self.run_eval()
                out["eval_returns"].append(last_eval)
                out["eval_marks"].append(step)
            bar.update()
            if done:
                bar.set_postfix(
                    {
                        "Eval_Return": f"{last_eval:.2f}",
                        "Recent_Train": f"{np.mean(window):.2f}",
                        "Critic_Loss": f"{np.mean(update_info.get('critic_loss', 0)):.4f}",
                    }
                )
        bar.close()
        env.close()
        out["model_info"] = model_info
        out["agent"] = agent
        return out
