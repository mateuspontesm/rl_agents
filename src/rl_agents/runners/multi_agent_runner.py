from collections import deque

import numpy as np
from tqdm.auto import tqdm

from rl_agents.buffers.multi_agent_buffers import (
    OnPolicyBufferMA,
    RecReplayBufferMA,
    ReplayBufferMA,
)
from rl_agents.multi_agent.maddpg import MADDPG
from rl_agents.multi_agent.mappo import MAPPO
from rl_agents.multi_agent.multi_agent_utils import MultiAgentSpec
from rl_agents.multi_agent.wrappers import OffPolicyWrapper, OnPolicyWrapper
from rl_agents.runners.run_utils import seed_everything

# ########################### FILE HEADER ########################## #
# Simple runners for the multi-agent learners, on PettingZoo-style
# parallel envs (per-agent dicts; tuple envs through TupleToDict):
# 1. OnPolicyRunnerMA: OnPolicyWrapper (MAPPO, MAA2C) and OnPolicyBufferMA,
#    updated on rollouts of rollout_length steps.
# 2. OffPolicyRunnerMA: OffPolicyWrapper (MADDPG, MATD3, MASAC) and
#    ReplayBufferMA (RecReplayBufferMA for recurrent learners), updated
#    every step after learning_starts.
# An episode ends for every agent when any agent's ends (the buffers'
# assumption); every agent must be in the dicts at every step. The episode
# return is the mean over agents of their summed rewards (the team reward
# for shared rewards); the per-agent returns are kept too.
# ################################################################## #


def check_all_agents(spec, data, what):
    """Raises if an agent of spec has no entry in the env's dict data."""
    missing = [a for a in spec.agents if a not in data]
    if missing:
        raise ValueError(
            f"The env's {what} have no entry for {missing}: every agent must be "
            "in the dicts at every step (for envs that remove agents, use "
            "supersuit.black_death_v3)."
        )


def env_state(spec, env):
    """env.state() when the critics see the env's state, else None."""
    if spec.centralized_critic and spec.state_space is not None:
        return env.state()
    return None


def evaluate(make_env, spec, agent, n_episodes, seed):
    """
    Mean return (over agents, then episodes) of n_episodes greedy episodes
    (explore=False), with the hidden states restarted at each episode.
    """
    env = make_env()
    returns = []
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + 22 * episode)
        check_all_agents(spec, obs, "observations")
        h_actor, _ = agent.reset()
        totals = {a: 0.0 for a in spec.agents}
        done = False
        while not done:
            actions, h_actor = agent.act(obs, hidden=h_actor, explore=False)
            obs, rewards, terminations, truncations, _ = env.step(
                agent.transform_action_for_env(actions)
            )
            for name, data in [
                ("observations", obs),
                ("rewards", rewards),
                ("terminations", terminations),
                ("truncations", truncations),
            ]:
                check_all_agents(spec, data, name)
            for a in spec.agents:
                totals[a] += float(rewards[a])
            done = any(terminations.values()) or any(truncations.values())
        returns.append(np.mean(list(totals.values())))
    env.close()
    return float(np.mean(returns))


class _Episodes:
    """Episode returns per agent and their mean, with the train outputs."""

    def __init__(self, spec, train_window):
        self.spec = spec
        self.window = deque(maxlen=train_window)
        self.out = {
            "train_returns": [],
            "agent_returns": {a: [] for a in spec.agents},
            "train_marks": [],
            "eval_returns": [],
            "eval_marks": [],
        }
        self.totals = {a: 0.0 for a in spec.agents}

    def add(self, rewards):
        for a in self.spec.agents:
            self.totals[a] += float(rewards[a])

    def end(self, step):
        team = float(np.mean(list(self.totals.values())))
        self.window.append(team)
        self.out["train_returns"].append(team)
        self.out["train_marks"].append(step)
        for a in self.spec.agents:
            self.out["agent_returns"][a].append(self.totals[a])
        self.totals = {a: 0.0 for a in self.spec.agents}


class OnPolicyRunnerMA:
    """
    Trains on-policy learners (MAPPO by default, or MAA2C) on a multi-agent
    env through OnPolicyWrapper and OnPolicyBufferMA (recurrent sequences for
    the recurrent groups): every rollout_length steps, one update on the
    rollout, then the buffer is emptied. Optional periodic greedy
    evaluation.

    make_env returns a new PettingZoo-style parallel env (possible_agents,
    observation_space(agent), action_space(agent), reset, step, and state()
    when it has a state_space; tuple envs through TupleToDict). spec_kwargs
    go to MultiAgentSpec.from_env (parameter_sharing, centralized_critic,
    global_obs_id), agent_kwargs to the wrapper and its learners (actor_kwargs,
    critic_kwargs, learners, ...) and buffer_kwargs to OnPolicyBufferMA
    (gamma, gae, gae_lmb, sequence_length, ...). With a centralized critic
    and the env's state_space, the critics see env.state(). Action masks are
    not passed (write your own loop for them).
    """

    def __init__(
        self,
        make_env,
        n_train_steps,
        learner=MAPPO,
        spec_kwargs=None,
        agent_kwargs=None,
        buffer_kwargs=None,
        rollout_length=512,
        n_eval_episodes=0,
        n_eval_points=100,
        train_seed=42,
        eval_seed=101,
        train_window=20,
        show_progress=True,
    ):
        self.make_env = make_env
        self.n_train_steps = n_train_steps
        self.rollout_length = rollout_length
        self.n_eval_episodes = n_eval_episodes
        self.n_eval_points = n_eval_points
        self.train_seed = train_seed
        self.eval_seed = eval_seed
        self.train_window = train_window
        self.show_progress = show_progress

        seed_everything(train_seed)
        env = make_env()
        self.spec = MultiAgentSpec.from_env(env, **(spec_kwargs or {}))
        env.close()
        self.agent = OnPolicyWrapper(self.spec, learner=learner, **(agent_kwargs or {}))
        self.buffer = OnPolicyBufferMA(
            self.spec, recurrent=self.agent.recurrent, **(buffer_kwargs or {})
        )

    def run_eval(self):
        """Mean return of n_eval_episodes greedy episodes (see evaluate)."""
        return evaluate(
            self.make_env, self.spec, self.agent, self.n_eval_episodes, self.eval_seed
        )

    def run_train(self):
        """
        Trains for n_train_steps env steps. Returns the train returns (mean
        over agents) and their steps, the per-agent returns, the evaluation
        returns and their steps, the last update info and the agent.
        """
        spec, agent, buffer = self.spec, self.agent, self.buffer
        env = self.make_env()
        eval_every = (
            max(1, self.n_train_steps // self.n_eval_points)
            if self.n_eval_points > 0
            else 0
        )
        episodes = _Episodes(spec, self.train_window)
        info, last_eval = {}, 0.0

        episode = 0
        obs, _ = env.reset(seed=self.train_seed)
        check_all_agents(spec, obs, "observations")
        state = env_state(spec, env)
        h_actor, h_critic = agent.reset()
        bar = tqdm(
            total=self.n_train_steps, desc="Training", disable=not self.show_progress
        )
        for step in range(1, self.n_train_steps + 1):
            actions, next_h_actor = agent.act(obs, hidden=h_actor)
            values, next_h_critic = agent.estimate_value(
                obs, state=state, hidden=h_critic
            )
            next_obs, rewards, terminations, truncations, _ = env.step(
                agent.transform_action_for_env(actions)
            )
            for name, data in [
                ("observations", next_obs),
                ("rewards", rewards),
                ("terminations", terminations),
                ("truncations", truncations),
            ]:
                check_all_agents(spec, data, name)
            next_state = env_state(spec, env)
            # Values of the next observations, to bootstrap truncations:
            next_values, _ = agent.estimate_value(
                next_obs, state=next_state, hidden=next_h_critic
            )
            buffer.push(
                obs,
                actions,
                rewards,
                next_obs,
                terminations,
                truncations,
                values,
                next_values,
                state=state,
                next_state=next_state,
                hidden_actor=h_actor,
                hidden_critic=h_critic,
            )
            episodes.add(rewards)
            obs, state = next_obs, next_state
            h_actor, h_critic = next_h_actor, next_h_critic

            # The episode ends for every agent when any agent's ends:
            done = any(terminations.values()) or any(truncations.values())
            if done:
                episodes.end(step)
                episode += 1
                obs, _ = env.reset(seed=self.train_seed + 101 * episode)
                check_all_agents(spec, obs, "observations")
                state = env_state(spec, env)
                h_actor, h_critic = agent.reset()

            # ######################## Update ######################## #
            if len(buffer) >= self.rollout_length:
                info = agent.update(buffer.sample())
                buffer.reset()

            # ###################### Evaluation ###################### #
            if self.n_eval_episodes > 0 and eval_every > 0 and step % eval_every == 0:
                last_eval = self.run_eval()
                episodes.out["eval_returns"].append(last_eval)
                episodes.out["eval_marks"].append(step)
            bar.update()
            if done:
                bar.set_postfix(
                    {
                        "Eval_Return": f"{last_eval:.2f}",
                        "Recent_Train": f"{np.mean(episodes.window):.2f}",
                    }
                )
        bar.close()
        env.close()
        out = episodes.out
        out["infos"] = info
        out["agent"] = agent
        return out


class OffPolicyRunnerMA:
    """
    Trains off-policy learners (MADDPG by default, MATD3 or MASAC) on a
    multi-agent env through OffPolicyWrapper and ReplayBufferMA, or
    RecReplayBufferMA when a group is recurrent (pushing the actors' hidden
    states): after learning_starts steps, updates_per_step updates on
    batches of batch_size steps every step. The exploration noises restart
    at each episode (reset_noise) and are seeded from train_seed (one seed
    per agent), so a seeded run repeats. Optional periodic greedy
    evaluation.

    make_env, spec_kwargs and agent_kwargs as in OnPolicyRunnerMA;
    buffer_kwargs go to the buffer (capacity, gamma, n_step, and
    sequence_length for RecReplayBufferMA, ignored otherwise).
    """

    def __init__(
        self,
        make_env,
        n_train_steps,
        learner=MADDPG,
        spec_kwargs=None,
        agent_kwargs=None,
        buffer_kwargs=None,
        batch_size=256,
        learning_starts=1_000,
        updates_per_step=1,
        n_eval_episodes=0,
        n_eval_points=100,
        train_seed=42,
        eval_seed=101,
        train_window=20,
        show_progress=True,
    ):
        self.make_env = make_env
        self.n_train_steps = n_train_steps
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.updates_per_step = updates_per_step
        self.n_eval_episodes = n_eval_episodes
        self.n_eval_points = n_eval_points
        self.train_seed = train_seed
        self.eval_seed = eval_seed
        self.train_window = train_window
        self.show_progress = show_progress

        seed_everything(train_seed)
        env = make_env()
        self.spec = MultiAgentSpec.from_env(env, **(spec_kwargs or {}))
        env.close()
        self.agent = OffPolicyWrapper(self.spec, learner=learner, **(agent_kwargs or {}))
        # The exploration noises have their own generators, which
        # seed_everything does not reach: one seed per agent, so a run repeats:
        k = 0
        for learner_ in self.agent.learners.values():
            for noise in getattr(learner_, "noise", None) or []:
                noise.seed(train_seed + k)
                k += 1
        buffer_kwargs = dict(buffer_kwargs or {})
        if any(self.agent.recurrent.values()):
            self.buffer = RecReplayBufferMA(self.spec, **buffer_kwargs)
        else:
            buffer_kwargs.pop("sequence_length", None)
            self.buffer = ReplayBufferMA(self.spec, **buffer_kwargs)

    def run_eval(self):
        """Mean return of n_eval_episodes greedy episodes (see evaluate)."""
        return evaluate(
            self.make_env, self.spec, self.agent, self.n_eval_episodes, self.eval_seed
        )

    def run_train(self):
        """
        Trains for n_train_steps env steps. Returns the train returns (mean
        over agents) and their steps, the per-agent returns, the evaluation
        returns and their steps, the last update info and the agent.
        """
        spec, agent, buffer = self.spec, self.agent, self.buffer
        recurrent_buffer = isinstance(buffer, RecReplayBufferMA)
        env = self.make_env()
        eval_every = (
            max(1, self.n_train_steps // self.n_eval_points)
            if self.n_eval_points > 0
            else 0
        )
        episodes = _Episodes(spec, self.train_window)
        info, last_eval = {}, 0.0

        episode = 0
        obs, _ = env.reset(seed=self.train_seed)
        check_all_agents(spec, obs, "observations")
        state = env_state(spec, env)
        h_actor, _ = agent.reset()
        agent.reset_noise()
        bar = tqdm(
            total=self.n_train_steps, desc="Training", disable=not self.show_progress
        )
        for step in range(1, self.n_train_steps + 1):
            actions, next_h_actor = agent.act(obs, hidden=h_actor, explore=True)
            next_obs, rewards, terminations, truncations, _ = env.step(
                agent.transform_action_for_env(actions)
            )
            for name, data in [
                ("observations", next_obs),
                ("rewards", rewards),
                ("terminations", terminations),
                ("truncations", truncations),
            ]:
                check_all_agents(spec, data, name)
            next_state = env_state(spec, env)
            hidden = {"hidden_actor": h_actor} if recurrent_buffer else {}
            buffer.push(
                obs,
                actions,
                rewards,
                next_obs,
                terminations,
                truncations,
                state=state,
                next_state=next_state,
                **hidden,
            )
            episodes.add(rewards)
            obs, state, h_actor = next_obs, next_state, next_h_actor

            # The episode ends for every agent when any agent's ends:
            done = any(terminations.values()) or any(truncations.values())
            if done:
                episodes.end(step)
                episode += 1
                obs, _ = env.reset(seed=self.train_seed + 101 * episode)
                check_all_agents(spec, obs, "observations")
                state = env_state(spec, env)
                h_actor, _ = agent.reset()
                agent.reset_noise()

            # ######################## Updates ######################## #
            if step >= self.learning_starts and len(buffer) >= self.batch_size:
                for _ in range(self.updates_per_step):
                    info = agent.update(buffer.sample(self.batch_size))

            # ###################### Evaluation ###################### #
            if self.n_eval_episodes > 0 and eval_every > 0 and step % eval_every == 0:
                last_eval = self.run_eval()
                episodes.out["eval_returns"].append(last_eval)
                episodes.out["eval_marks"].append(step)
            bar.update()
            if done:
                bar.set_postfix(
                    {
                        "Eval_Return": f"{last_eval:.2f}",
                        "Recent_Train": f"{np.mean(episodes.window):.2f}",
                    }
                )
        bar.close()
        env.close()
        out = episodes.out
        out["infos"] = info
        out["agent"] = agent
        return out
