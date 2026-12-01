from dataclasses import dataclass

# ########################### FILE HEADER ########################## #
# EnvSpec: what the single-agent agents and buffers need to know about the
# env (its spaces and number of envs), built once from a supported env
# (from_env) or by hand for simulators that do not follow gym. The
# multi-agent counterpart is MultiAgentSpec (multi_agent/multi_agent_utils.py).
# ################################################################## #


@dataclass
class EnvSpec:
    """
    The env as seen by an agent or a buffer:
    - observation_space, action_space: the spaces of a single env;
    - num_envs: the number of envs of a vector env (its inputs have a leading
      [num_envs] dimension, even with 1 env), or None for a single env.

        spec = EnvSpec.from_env(env)  # gym/gymnasium env, single or vector
        spec = EnvSpec(observation_space, action_space, num_envs=8)
        agent = PPO(spec)
        buffer = OnPolicyBuffer(spec)
    """

    observation_space: object
    action_space: object
    num_envs: int = None

    def __post_init__(self):
        if self.num_envs is not None and self.num_envs < 1:
            raise ValueError(f"num_envs must be at least 1, got {self.num_envs}.")

    @classmethod
    def from_env(cls, env):
        """
        From a gym/gymnasium env, single or vector (num_envs and the
        single_observation_space / single_action_space of vector envs). This
        is the only place that reads env objects: extend it to support other
        env APIs.
        """
        if hasattr(env, "num_envs"):
            return cls(
                env.single_observation_space,
                env.single_action_space,
                num_envs=env.num_envs,
            )
        return cls(env.observation_space, env.action_space)
