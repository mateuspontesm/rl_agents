import gymnasium
import numpy as np

# ########################### FILE HEADER ########################## #
# Repeated cooperative matrix games, for the multi-agent tests: at each step
# every agent picks an action and all agents get the payoff of the joint
# action. The climbing and penalty games are from C. Claus and C. Boutilier,
# "The Dynamics of Reinforcement Learning in Cooperative Multiagent
# Systems", AAAI 1998. Per-agent tuples, as RWARE and LBF (TupleToDict gives
# the dict API).
# 1. MatrixGame
# 2. create_climbing_game, create_penalty_game
# ################################################################## #


class MatrixGame(gymnasium.Env):
    """
    A matrix game repeated for ep_length steps (then truncated, never
    terminated). payoff_matrix has one axis per agent, of the size of its
    action set: entry [a_1, ..., a_n] is the shared reward of that joint
    action.

    With last_action_state, every agent observes the previous joint action,
    the agents' one-hot actions concatenated (after a reset, as if the joint
    action were (0, ..., 0)); otherwise a constant 0.
    """

    def __init__(self, payoff_matrix, ep_length, last_action_state=True):
        self.payoff = np.asarray(payoff_matrix, dtype=np.float32)
        self.num_actions = list(self.payoff.shape)
        self.n_agents = self.payoff.ndim
        self.ep_length = ep_length
        self.last_action_state = last_action_state

        self.action_space = gymnasium.spaces.Tuple(
            gymnasium.spaces.Discrete(n) for n in self.num_actions
        )
        size = sum(self.num_actions) if last_action_state else 1
        agent_obs = gymnasium.spaces.Box(0.0, 1.0, (size,), np.float32)
        self.observation_space = gymnasium.spaces.Tuple(
            agent_obs for _ in range(self.n_agents)
        )
        # One-hot offset of each agent's action in the observation:
        self._offsets = np.cumsum([0] + self.num_actions[:-1])
        self._t = 0
        self._joint_action = (0,) * self.n_agents

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        self._joint_action = (0,) * self.n_agents
        return self._observe(), {}

    def step(self, actions):
        self._joint_action = tuple(int(a) for a in actions)
        self._t += 1
        reward = float(self.payoff[self._joint_action])
        truncated = self._t >= self.ep_length
        rewards = [reward for _ in range(self.n_agents)]
        return self._observe(), rewards, False, truncated, {}

    def _observe(self):
        """The same observation for every agent (a copy each)."""
        if not self.last_action_state:
            obs = np.zeros(1, dtype=np.float32)
        else:
            obs = np.zeros(sum(self.num_actions), dtype=np.float32)
            obs[self._offsets + np.array(self._joint_action)] = 1.0
        return tuple(obs.copy() for _ in range(self.n_agents))


def create_climbing_game(ep_length, last_action_state=True):
    """
    Claus and Boutilier's climbing game (two agents, three actions each):
    the optimal joint action (11) sits next to the largest penalties (-30),
    so independent learners tend to settle on a safer, worse action.
    """
    payoff = [
        [11, -30, 0],
        [-30, 7, 6],
        [0, 0, 5],
    ]
    return MatrixGame(payoff, ep_length, last_action_state)


def create_penalty_game(penalty, ep_length, last_action_state=True):
    """
    Claus and Boutilier's penalty game (two agents, three actions each): two
    optimal joint actions, (0, 0) and (2, 2), worth 10; mixing them, (0, 2)
    or (2, 0), costs penalty (<= 0), so the agents must agree on one.
    """
    if penalty > 0:
        raise ValueError(f"penalty must be <= 0, not {penalty}.")
    payoff = [
        [10, 0, penalty],
        [0, 2, 0],
        [penalty, 0, 10],
    ]
    return MatrixGame(payoff, ep_length, last_action_state)
