import os
from collections import deque
from typing import Callable

import gymnasium
import numpy as np
import torch
from tqdm.auto import tqdm

from rl_agents.buffers.buffer import OnPolicyBuffer
from rl_agents.buffers.rec_buffer import RecOnPolicyBuffer
from rl_agents.buffers.rec_replay_buffer import RecReplayBuffer
from rl_agents.buffers.replay_buffer import ReplayBuffer
from rl_agents.common.env_spec import EnvSpec
from rl_agents.runners.run_utils import seed_everything
from rl_agents.single_agent.ddpg import DDPG
from rl_agents.single_agent.sac import SAC
from rl_agents.single_agent.td3 import TD3


class OffPolicyRunner:
    """
    Trains an off-policy agent (DDPG, TD3 or SAC) on a single environment,
    updating it every step once the replay buffer holds batch_size
    transitions, with optional periodic evaluation.

    make_env is a function returning a new environment. agent_kwargs go to
    the agent (e.g. actor_kwargs={"rec": True}, critic_kwargs={"rec": True})
    and to the buffer; recurrent agents
    (agent.rec) use RecReplayBuffer.
    """

    def __init__(
        self,
        make_env,
        n_train_steps,
        algo="ddpg",
        n_eval_episodes=0,
        agent_kwargs={},
        save_best_model=False,
        train_seed=42,
        eval_seed=101,
        batch_size=256,
        n_eval_points=100,
        train_window=20,
    ):
        self.make_env = make_env
        self.agent_kwargs = agent_kwargs
        self.save_best_model = save_best_model
        self.train_seed = train_seed
        self.eval_seed = eval_seed
        self.batch_size = batch_size
        self.algo = algo
        self.n_train_steps = n_train_steps
        self.n_eval_points = n_eval_points
        self.n_eval_episodes = n_eval_episodes
        self.train_window = train_window

        self.reset()

    def reset(self):
        seed_everything(self.train_seed)
        self.agent, self.buffer = self.make_agent()

        self.reward_window = deque(maxlen=self.train_window)
        self.train_rewards = []
        self.eval_rewards = []
        self.train_marks = []
        self.eval_marks = []
        self.time_marks = []
        self.ep_idx = 0
        self.global_step = 0
        self.best_eval_return = -np.inf
        self.best_model_state = None
        self.last_eval_return = 0.0

    def make_agent(self):
        """Builds the agent for self.algo and its buffer."""
        env = self.make_env()
        algo_map = {
            "ddpg": DDPG,
            "td3": TD3,
            "sac": SAC,
        }
        # check algorithm is valid:
        if self.algo not in algo_map:
            raise ValueError(
                f"Unknown off-policy algorithm '{self.algo}', choose from {list(algo_map)}"
            )

        algo_class = algo_map[self.algo]
        spec = EnvSpec.from_env(env)
        agent = algo_class(spec, **self.agent_kwargs)
        # The exploration noise (DDPG / TD3) has its own generator, which
        # seed_everything does not reach: seed it too, so a run repeats:
        if getattr(agent, "noise", None) is not None:
            agent.noise.seed(self.train_seed)

        # Recurrent agents (recurrent networks) get the sequence buffer:
        if agent.rec:
            buffer = RecReplayBuffer(spec, **self.agent_kwargs)
        else:
            buffer = ReplayBuffer(spec, **self.agent_kwargs)

        return agent, buffer

    def run_eval(self):
        """Mean return of n_eval_episodes greedy episodes (explore=False)."""
        eval_env = self.make_env()
        agent = self.agent

        ep_rewards = []
        for episode in range(self.n_eval_episodes):
            obs, _ = eval_env.reset(seed=self.eval_seed + 22 * episode)
            done = False
            ep_reward = 0
            h_actor, h_critic = agent.reset(1)

            while not done:
                action, h_actor = agent.act(obs, hidden=h_actor, explore=False)
                env_action = agent.transform_action_for_env(action)
                obs, reward, terminal, truncated, info = eval_env.step(env_action)
                done = terminal or truncated

                ep_reward += reward
            ep_rewards.append(ep_reward)
        eval_env.close()
        return np.mean(ep_rewards)

    def run_train(self, n_train_steps=None):
        """
        Trains for n_train_steps env steps (default self.n_train_steps).
        Calling it again continues from the last run.
        """
        if n_train_steps is None:
            n_train_steps = self.n_train_steps

        eval_interval = (
            max(1, n_train_steps // self.n_eval_points) if self.n_eval_points > 0 else 0
        )

        env = self.make_env()
        agent = self.agent
        buffer = self.buffer

        step_loop = tqdm(total=n_train_steps, desc="Training", leave=True)
        # Continue the episode count (and seeds) from the last run:
        ep_idx = self.ep_idx
        step_idx = 0
        update_info = {}
        train_rewards = []
        eval_rewards = []

        # ######################## Training loop ######################## #
        while step_idx < n_train_steps:

            obs, _ = env.reset(seed=self.train_seed + 101 * ep_idx)
            h_actor, _ = agent.reset(1)
            # New noise processes for the episode (DDPG / TD3):
            if hasattr(agent, "reset_noise"):
                agent.reset_noise()

            done = False
            ep_reward = 0
            value = None
            # ################# Single Episode Loop ################ #
            while not done and step_idx < n_train_steps:
                action, next_h_actor = agent.act(obs, hidden=h_actor, explore=True)
                # Env format for the env (e.g. indices), the agent's for the buffer:
                env_action = agent.transform_action_for_env(action)
                next_obs, reward, terminal, truncated, info = env.step(env_action)
                done = terminal or truncated

                # Push the transition (done = terminal or truncated):
                transition = {
                    "observation": obs,
                    "action": action,
                    "reward": reward,
                    "next_observation": next_obs,
                    "done": done,
                    "terminal": terminal,
                    "hidden_actor": h_actor,
                }
                buffer.push(**transition)

                # Move to the next step:
                ep_reward += reward
                obs = next_obs
                h_actor = next_h_actor

                # ###################### Training ###################### #
                if len(buffer) >= self.batch_size:
                    batch = buffer.sample(self.batch_size)
                    update_info = agent.update(batch)

                # ################### Evaluation ################### #
                if (
                    (self.n_eval_episodes > 0)
                    and (eval_interval > 0)
                    and (step_idx % eval_interval == 0)
                ):
                    self.last_eval_return = self.run_eval()
                    self.eval_rewards.append(self.last_eval_return)
                    self.eval_marks.append(step_idx + self.global_step)

                    if self.save_best_model and (
                        self.last_eval_return > self.best_eval_return
                    ):
                        self.best_eval_return = self.last_eval_return
                        self.best_model_state = agent.get_model()["state_dict"]
                        torch.save(self.best_model_state, "best_model.pt")
                step_idx += 1
                # ################### End of training ################## #
                step_loop.update()

            # ################### End of single episode ################### #
            self.reward_window.append(ep_reward)
            self.train_rewards.append(ep_reward)
            self.train_marks.append(step_idx + self.global_step - 1)

            recent_train_perf = (
                np.mean(self.reward_window) if len(self.reward_window) > 0 else 0.0
            )
            td_error = np.mean(update_info.get("td_error", 0))
            step_loop.set_postfix(
                {
                    "Eval_Return": f"{self.last_eval_return:.2f}",
                    "Recent_Train": f"{recent_train_perf:.2f} \n",
                    "Actor_Loss": f"{update_info.get('actor_loss', 0):.4f}",
                    "Critic_Loss": f"{update_info.get('critic_loss', 0):.4f}",
                    "TD_Error": f"{td_error:.4f}",
                }
            )
            ep_idx += 1

        step_loop.close()
        env.close()
        output = {
            "train_returns": self.train_rewards,
            "train_marks": self.train_marks,
            "eval_returns": self.eval_rewards,
            "eval_marks": self.eval_marks,
            "agent": agent,
        }
        self.ep_idx = ep_idx
        self.global_step += step_idx
        return output

    def get_train_results(self):
        return {
            "train_returns": self.train_rewards,
            "train_marks": self.train_marks,
            "eval_returns": self.eval_rewards,
            "eval_marks": self.eval_marks,
            "agent": self.agent,
        }
