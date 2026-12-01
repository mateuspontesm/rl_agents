import torch

from rl_agents.common.utils import (
    action_to_env,
    format_obs,
    get_flat_dim,
    get_obs_shape,
    to_batch,
    to_numpy_action,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_actor(model, spec):
    """
    Actor rebuilt from get_model() (its class, keyword arguments and weights)
    and the EnvSpec, without an agent (e.g. for deployment).
    """
    actor_class, actor_kwargs = model["actor_class"], model["actor_kwargs"]
    actor = actor_class(spec.observation_space, spec.action_space, **actor_kwargs)
    actor.load_state_dict(model["state_dict"])
    return actor


class BaseAgent:
    """
    Base class of the single-agent algorithms: the spaces, acting, initial
    hidden states, learning rates and saving / loading the actor.

    An agent is built from an EnvSpec (common/env_spec.py):

        PPO(EnvSpec.from_env(env))
        PPO(EnvSpec(obs_space, act_space))  # single env
        PPO(EnvSpec(obs_space, act_space, num_envs=8))

    The spaces are those of a single env. With num_envs (a vector env), act
    and estimate_value take and return a leading [num_envs] dimension.
    Observations are passed to the networks as the env returns them, with the
    batch (and sequence) dimensions added: [batch, (seq_len,) *obs_shape].

    Actions are flat vectors, as the buffers store them (see action_to_env).
    act returns them in this format, and transform_action_for_env converts
    them for env.step:

        action, h = agent.act(obs, hidden=h)
        next_obs, reward, terminal, truncated, info = env.step(
            agent.transform_action_for_env(action)
        )
        buffer.push(observation=obs, action=action, ...)

    A subclass (see PPO or TD3) builds its networks in __init__, as
    cls(observation_space, action_space, **kwargs), and sets:
    - self.actor and self.critic (the critic used by estimate_value and
      reset), self.actor_class and self.actor_kwargs (saved by get_model);
    - self.rec_actor and self.rec_critic: whether each network is recurrent
      (init_state returns a hidden state), and self.rec = either of them, as
      then the data comes in sequences [batch, seq_len, ...];
    - self.actor_optim, self.critic_optim, self.actor_lr and self.critic_lr;
    and implements estimate_value and update.

    Other keyword arguments are ignored, so the same dict can be given to
    several agents (and to the buffers).
    """

    def __init__(self, spec, masking=False, **kwargs):
        self.spec = spec
        self.observation_space = spec.observation_space
        self.action_space = spec.action_space
        self.num_envs = spec.num_envs
        self.is_vector_env = spec.num_envs is not None
        # Pass the action masks to the actor:
        self.masking = masking

        # Observation shape (as stored and passed to the networks):
        self.obs_shape = get_obs_shape(self.observation_space)
        # Size of an action (flat, with one-hot Discrete parts):
        self.num_actions = get_flat_dim(self.action_space)

    def _mask(self, action_mask):
        """The action masks for the actor (None without masking)."""
        return action_mask if self.masking else None

    def _obs_to_batch(self, obs):
        """
        Observations from a single env or a vector env as a tensor
        [batch, *obs_shape], or [batch, 1, *obs_shape] when a network is
        recurrent.
        """
        obs = format_obs(obs, self.observation_space)
        return to_batch(obs, self.obs_shape, self.rec, DEVICE)

    def reset(self, batch_size=1):
        """
        Initial hidden states of the actor and critic for batch_size envs
        (None for feedforward networks).
        """
        h_actor = self.actor.init_state(batch_size)
        h_critic = self.critic.init_state(batch_size)
        return h_actor, h_critic

    def act(self, state, hidden=None, action_mask=None, explore=True):
        """
        Action for a state [*obs_shape] (single env) or [num_envs, *obs_shape],
        as a flat vector [action_dim] (or [num_envs, action_dim]) in the format
        of the buffers, and the new actor hidden state. explore samples the
        action (else the most likely one, or the mean). Use
        transform_action_for_env before env.step. The observations are
        formatted, act_tensor gives the actions, which are returned as numpy
        arrays.
        """
        state = self._obs_to_batch(state)
        action, new_hidden = self.act_tensor(state, hidden, action_mask, explore)
        return to_numpy_action(action, self.is_vector_env), new_hidden

    def act_tensor(self, states, hidden=None, action_mask=None, explore=True):
        """
        Actions [N, action_dim] (a tensor on the agents' device, in the format
        of the buffers) for observations already batched as the networks take
        them, [N, *obs_shape] tensors on the device ([N, 1, *obs_shape] for
        recurrent networks), without formatting or checks, and the new actor
        hidden state. For loops that stay in torch (e.g. model rollouts); act
        is this with the observation formatting and numpy outputs.
        """
        if self.rec_actor and hidden is None:
            raise ValueError("The actor is recurrent: pass its hidden state")

        with torch.no_grad():
            return self.actor.act(
                states,
                hidden=hidden,
                action_mask=self._mask(action_mask),
                explore=explore,
            )

    def transform_action_for_env(self, action):
        """
        Action from act (single env or vector env) in the format of the env:
        indices for Discrete and MultiDiscrete parts, 0/1 for MultiBinary,
        values clipped to the bounds for Box, a tuple for Tuple spaces (see
        action_to_env). An actor with its own transform_action_for_env method
        (e.g. for another action encoding) is used instead.
        """
        transform = getattr(self.actor, "transform_action_for_env", None)
        if transform is not None:
            return transform(action)
        return action_to_env(action, self.action_space)

    def get_model(self):
        """
        The actor's class and keyword arguments ("actor_class",
        "actor_kwargs") and weights ("state_dict"), to save it and rebuild it
        later (load_actor, or load_actor_state on an agent built the same way).
        """
        return {
            "actor_class": self.actor_class,
            "actor_kwargs": dict(self.actor_kwargs),
            "state_dict": self.actor.state_dict(),
        }

    def update_lr(self, fraction):
        """Set both learning rates to fraction of their initial value."""
        self.actor_optim.param_groups[0]["lr"] = fraction * self.actor_lr
        self.critic_optim.param_groups[0]["lr"] = fraction * self.critic_lr

    def load_actor_state(self, state_dict):
        """Load actor weights, such as get_model()["state_dict"]."""
        self.actor.load_state_dict(state_dict)

    def detach_hidden(self, hidden):
        """Detach a hidden state from the graph (None if not recurrent)."""
        if hidden is None:
            detached_hidden = None
        elif isinstance(hidden, (list, tuple)):
            detached_hidden = tuple(h.detach() for h in hidden)
        else:
            detached_hidden = hidden.detach()
        return detached_hidden
