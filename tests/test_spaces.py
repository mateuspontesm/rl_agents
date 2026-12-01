# ################################################################## #
#                      Import main package stuff                     #
# ################################################################## #

# ################################################################## #
#                   Import libraries needed to run                   #
# ################################################################## #
import time
from collections import deque

import gym
import gymnasium
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tqdm import tqdm

from rl_agents.buffers.buffer import OnPolicyBuffer
from rl_agents.buffers.prioritized_replay import PrioritizedReplayWrapper
from rl_agents.buffers.rec_buffer import RecOnPolicyBuffer
from rl_agents.buffers.rec_replay_buffer import RecReplayBuffer
from rl_agents.buffers.replay_buffer import ReplayBuffer
from rl_agents.common.env_spec import EnvSpec
from rl_agents.single_agent.a2c import A2C
from rl_agents.single_agent.ddpg import DDPG
from rl_agents.single_agent.poc_memory_env import PocMemoryEnv, PocMemoryEnvMD
from rl_agents.single_agent.ppo import PPO
from rl_agents.single_agent.td3 import TD3


def action_one_hot_to_discrete(env, action):
    sizes = env.action_space.nvec
    t_action = np.split(
        action, np.array([sum(sizes[:ii]) for ii in range(1, len(sizes))])
    )
    acs = np.array([np.argmax(ac) for ac in t_action])
    return acs


def action_relaxed_to_bernoulli(env, action):
    return (action >= 0.5).astype(np.float32)


def test_off(
    env,
    batch_size=256,
    n_episodes=500,
    max_ep_len=100,
    agent_kwargs={},
):
    # Reproducibility:
    seed = 42
    # define env:
    # env = gymnasium.make(env_id)
    # env = PocMemoryEnv(glob=False, freeze=True)
    start_time = time.time()
    agent_class = DDPG
    spec = EnvSpec.from_env(env)
    agent = agent_class(spec, **agent_kwargs)
    if agent_kwargs.get("rec", False):
        buffer = RecReplayBuffer(spec, **agent_kwargs)
    else:
        buffer = ReplayBuffer(spec, **agent_kwargs)

    # Simulation variables:
    ep_rewards = np.zeros(n_episodes)
    ep_loop = tqdm(range(n_episodes), desc="Episode", leave=False)
    reward_window = deque(maxlen=10)

    for ep in ep_loop:
        obs, _ = env.reset(seed=(ep * 101))
        ha_t, _ = agent.reset(1)
        # ha_t = agent.actor.init_state(1)
        # hc_t = agent.critic.init_state(1)
        done = False
        terminal = False
        truncated = False
        ep_reward = 0
        ep_duration = 0
        value = None
        while not (done or terminal):
            ep_duration += 1
            action, ha_tp1 = agent.act(obs, hidden=ha_t)
            # value, hc_tp1 = agent.estimate_value(obs, hidden=hc_t)
            if isinstance(env.action_space, gymnasium.spaces.Discrete):
                next_obs, reward, terminal, truncated, info = env.step(
                    np.argmax(action)
                )
            elif isinstance(env.action_space, gymnasium.spaces.MultiDiscrete):
                next_obs, reward, terminal, truncated, info = env.step(
                    action_one_hot_to_discrete(env, action)
                )
            elif isinstance(env.action_space, gymnasium.spaces.MultiBinary):
                next_obs, reward, terminal, truncated, info = env.step(
                    action_relaxed_to_bernoulli(env, action)
                )
            else:
                next_obs, reward, terminal, truncated, info = env.step(action)

            done = terminal or truncated

            # get next value:
            # next_value, _ = agent.estimate_value(next_obs, hidden=hc_tp1)
            # print(obs, action, reward, next_obs, done, value)
            if agent_kwargs.get("rec", False):
                buffer.push(
                    observation=obs,
                    action=action,
                    reward=reward,
                    next_observation=next_obs,
                    done=done,
                    terminal=terminal,
                    # value=value,
                    # next_value=next_value,
                    hidden_actor=ha_t,
                    # hidden_critic=hc_t,
                )
            else:
                buffer.push(
                    observation=obs,
                    action=action,
                    reward=reward,
                    next_observation=next_obs,
                    done=done,
                    terminal=terminal,
                    # value=value,
                    # next_value=next_value,
                )
            ep_reward += reward

            obs = next_obs
            ha_t = ha_tp1
            # hc_t = hc_tp1

        if len(buffer) >= batch_size:
            batch = buffer.sample(batch_size=batch_size)
            _ = agent.update(batch)
            # buffer.reset()
        ep_rewards[ep] = ep_reward
        reward_window.append(ep_reward)

        ep_loop.set_postfix_str(
            s="Ep_reward: " + "{:.2f}".format(np.mean(reward_window))
        )
    end_time = time.time()
    print(type(agent.actor), ": Works", "   Duration: ", (end_time - start_time))
    return ep_rewards


def test_sim(
    env,
    batch_size=256,
    n_episodes=500,
    max_ep_len=100,
    agent_kwargs={},
):
    # Reproducibility:
    start_time = time.time()
    seed = 42
    # define env:
    # env = gymnasium.make(env_id)
    # env = PocMemoryEnv(glob=False, freeze=True)

    agent_class = PPO
    spec = EnvSpec.from_env(env)
    agent = agent_class(spec, **agent_kwargs)
    if agent_kwargs.get("rec", False):
        buffer = RecOnPolicyBuffer(spec, **agent_kwargs)
    else:
        buffer = OnPolicyBuffer(spec, **agent_kwargs)

    print(type(agent.actor), " :", end="")
    # Simulation variables:
    ep_rewards = np.zeros(n_episodes)
    ep_loop = tqdm(range(n_episodes), desc="Episode", leave=False)
    reward_window = deque(maxlen=10)

    for ep in ep_loop:
        obs, _ = env.reset(seed=(ep * 101))
        ha_t, hc_t = agent.reset(1)
        # ha_t = agent.actor.init_state(1)
        # hc_t = agent.critic.init_state(1)
        done = False
        terminal = False
        truncated = False
        ep_reward = 0
        ep_duration = 0
        value = None
        while not (done or terminal):
            ep_duration += 1
            action, ha_tp1 = agent.act(obs, hidden=ha_t)
            value, hc_tp1 = agent.estimate_value(obs, hidden=hc_t)

            if agent_kwargs.get("one_hot_action", False):
                if isinstance(env.action_space, gymnasium.spaces.Discrete):
                    next_obs, reward, terminal, truncated, info = env.step(
                        np.argmax(action)
                    )
                elif isinstance(env.action_space, gymnasium.spaces.MultiDiscrete):
                    next_obs, reward, terminal, truncated, info = env.step(
                        action_one_hot_to_discrete(env, action)
                    )
            else:
                next_obs, reward, terminal, truncated, info = env.step(action)

            done = terminal or truncated

            # get next value:
            next_value, _ = agent.estimate_value(next_obs, hidden=hc_tp1)
            # print(obs, action, reward, next_obs, done, value)
            if agent_kwargs.get("rec", False):
                buffer.push(
                    observation=obs,
                    action=action,
                    reward=reward,
                    next_observation=next_obs,
                    done=done,
                    terminal=terminal,
                    value=value,
                    next_value=next_value,
                    hidden_actor=ha_t,
                    hidden_critic=hc_t,
                )
            else:
                buffer.push(
                    observation=obs,
                    action=action,
                    reward=reward,
                    next_observation=next_obs,
                    done=done,
                    terminal=terminal,
                    value=value,
                    next_value=next_value,
                )
            ep_reward += reward

            obs = next_obs
            ha_t = ha_tp1
            hc_t = hc_tp1

        if len(buffer) >= batch_size:
            batch = buffer.sample()
            _ = agent.update(batch)
            buffer.reset()
        ep_rewards[ep] = ep_reward
        reward_window.append(ep_reward)

        ep_loop.set_postfix_str(
            s="Ep_reward: " + "{:.2f}".format(np.mean(reward_window))
        )
    end_time = time.time()
    print(type(agent.actor), ": Works", "   Duration: ", (end_time - start_time))
    return ep_rewards


from dataclasses import dataclass

from gymnasium.spaces.space import Space


@dataclass
class DummyEnv(gym.Env):
    observation_space: Space
    action_space: Space

    def step(self, action):
        assert self.action_space.contains(action)
        reward = self._np_random.standard_normal()
        self.count -= 1
        terminal = False
        truncated = False
        if self.count <= 0:
            terminal = True
            truncated = True
        return self.observation_space.sample(), reward, terminal, truncated, {}

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            super().reset(seed=seed)
        self.count = self._np_random.integers(20, 60)
        return self.observation_space.sample(), {}


if __name__ == "__main__":

    print("# ###################### Testing Discrete ###################### #")
    obs_space = gymnasium.spaces.Box(0, 10, shape=(3,))
    action_space = gymnasium.spaces.Discrete(4)
    env = DummyEnv(obs_space, action_space)

    agent_kwargs = {"rec": False, "one_hot_action": True}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": False, "one_hot_action": False}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True, "one_hot_action": True}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True, "one_hot_action": False}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    print("# #################### Testing MultiDiscrete ################### #")
    obs_space = gymnasium.spaces.Box(0, 10, shape=(3,))
    action_space = gymnasium.spaces.MultiDiscrete([6, 4])
    env = DummyEnv(obs_space, action_space)

    agent_kwargs = {"rec": False, "one_hot_action": True}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": False, "one_hot_action": False}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True, "one_hot_action": True}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True, "one_hot_action": False}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    print("# ##################### Testing MultiBinary #################### #")
    obs_space = gymnasium.spaces.Box(0, 10, shape=(3,))
    action_space = gymnasium.spaces.MultiBinary(4)
    env = DummyEnv(obs_space, action_space)

    agent_kwargs = {"rec": False, "one_hot_action": False}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True, "one_hot_action": False}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    print("# ###################### Testing Gaussian ###################### #")
    obs_space = gymnasium.spaces.Box(0, 10, shape=(3,))
    action_space = gymnasium.spaces.Box(0, 5, shape=(5,))
    env = DummyEnv(obs_space, action_space)

    agent_kwargs = {"rec": False}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True}
    reward = test_sim(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    print("# ################# Testing Relaxed Categorical ################ #")
    obs_space = gymnasium.spaces.Box(0, 10, shape=(3,))
    action_space = gymnasium.spaces.Discrete(6)
    env = DummyEnv(obs_space, action_space)

    agent_kwargs = {"rec": False, "one_hot_action": True}
    reward = test_off(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True, "one_hot_action": True}
    reward = test_off(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    print("# ################ Testing Relaxed MultiDiscrete ############### #")
    obs_space = gymnasium.spaces.Box(0, 10, shape=(3,))
    action_space = gymnasium.spaces.MultiDiscrete([6, 4])
    env = DummyEnv(obs_space, action_space)

    agent_kwargs = {"rec": False, "one_hot_action": True}
    reward = test_off(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True, "one_hot_action": True}
    reward = test_off(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    print("# ################# Testing Relaxed MultiBinary ################ #")
    obs_space = gymnasium.spaces.Box(0, 10, shape=(3,))
    action_space = gymnasium.spaces.MultiBinary(4)
    env = DummyEnv(obs_space, action_space)

    agent_kwargs = {"rec": False, "one_hot_action": False}
    reward = test_off(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True, "one_hot_action": False}
    reward = test_off(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    print("# #################### Testing Deterministic ################### #")
    obs_space = gymnasium.spaces.Box(0, 10, shape=(3,))
    action_space = gymnasium.spaces.Box(0, 5, shape=(5,))
    env = DummyEnv(obs_space, action_space)

    agent_kwargs = {"rec": False}
    reward = test_off(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)

    agent_kwargs = {"rec": True}
    reward = test_off(env=env, n_episodes=30, batch_size=256, agent_kwargs=agent_kwargs)
