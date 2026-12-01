import gymnasium
import numpy as np

# ########################### FILE HEADER ########################## #
# Adapters from other multi-agent env APIs to the per-agent dicts of the
# PettingZoo parallel API, the interface of the multi-agent wrappers and
# buffers:
# 1. TupleToDict: envs with one entry per agent in tuples or lists (RWARE,
#    LBF, the matrix games), optionally adding agent indicators.
# ################################################################## #


class TupleToDict:
    """
    A per-agent tuple env (observation and action spaces are Tuples, reset
    and step use one entry per agent, as RWARE, LBF or the matrix games) as a
    PettingZoo-style parallel env:
    - possible_agents (agent_0, agent_1, ... or agent_names), and
      observation_space(agent), action_space(agent);
    - reset(seed, options) -> (observations, infos) and step(actions) ->
      (observations, rewards, terminations, truncations, infos), all dicts.
    A single reward, done, terminated or truncated is repeated for every agent.
    Gymnasium (5 values from step) and old gym (4 values: done) envs work.

    With agent_indicator, each agent's (flat) observation gets a one-hot of
    its index appended (like supersuit.agent_indicator_v0 for PettingZoo
    envs). Off by default: observations are given as the env returns them.
    """

    def __init__(self, env, agent_names=None, agent_indicator=False):
        self.env = env
        n_agents = len(env.observation_space)
        self.possible_agents = (
            [f"agent_{i}" for i in range(n_agents)]
            if agent_names is None
            else list(agent_names)
        )
        self.agents = list(self.possible_agents)
        self.agent_indicator = agent_indicator
        self._observation_spaces = {
            agent: self._indicator_space(space, i)
            for i, (agent, space) in enumerate(
                zip(self.possible_agents, env.observation_space)
            )
        }
        self._action_spaces = dict(zip(self.possible_agents, env.action_space))

    def observation_space(self, agent):
        return self._observation_spaces[agent]

    def action_space(self, agent):
        return self._action_spaces[agent]

    def reset(self, seed=None, options=None):
        output = self.env.reset(seed=seed, options=options)
        # Gymnasium returns (observations, info), old gym the observations:
        if (
            isinstance(output, tuple)
            and len(output) == 2
            and isinstance(output[1], dict)
        ):
            observations, info = output
        else:
            observations, info = output, {}
        self.agents = list(self.possible_agents)
        return self._observations(observations), self._per_agent(info, {})

    def step(self, actions):
        output = self.env.step(tuple(actions[a] for a in self.possible_agents))
        if len(output) == 5:
            observations, rewards, terminated, truncated, info = output
        else:
            observations, rewards, done, info = output
            terminated, truncated = done, False
        return (
            self._observations(observations),
            self._per_agent(rewards, 0.0),
            self._per_agent(terminated, False),
            self._per_agent(truncated, False),
            self._per_agent(info, {}),
        )

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        return self.env.close()

    def _per_agent(self, value, default):
        """One value per agent: a list or tuple per agent, or one value repeated."""
        if isinstance(value, (list, tuple)) and len(value) == len(self.possible_agents):
            return dict(zip(self.possible_agents, value))
        if isinstance(value, np.ndarray) and value.shape == (
            len(self.possible_agents),
        ):
            return dict(zip(self.possible_agents, value.tolist()))
        if value is None:
            value = default
        return {agent: value for agent in self.possible_agents}

    def _observations(self, observations):
        return {
            agent: self._indicator(np.asarray(obs), i)
            for i, (agent, obs) in enumerate(zip(self.possible_agents, observations))
        }

    def _indicator_space(self, space, index):
        if not self.agent_indicator:
            return space
        if not isinstance(space, gymnasium.spaces.Box) or len(space.shape) != 1:
            raise ValueError(
                f"agent_indicator appends a one-hot to flat Box observations, "
                f"not to {space}."
            )
        n = len(self.env.observation_space)
        low = np.concatenate([space.low.astype(np.float32), np.zeros(n, np.float32)])
        high = np.concatenate([space.high.astype(np.float32), np.ones(n, np.float32)])
        return gymnasium.spaces.Box(low, high, dtype=np.float32)

    def _indicator(self, obs, index):
        if not self.agent_indicator:
            return obs
        one_hot = np.zeros(len(self.possible_agents), dtype=np.float32)
        one_hot[index] = 1.0
        return np.concatenate([obs.astype(np.float32).reshape(-1), one_hot])
