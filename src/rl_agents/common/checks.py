import copy
import inspect

import numpy as np
import torch

from rl_agents.common.utils import get_action_dim, get_flat_dim, get_space_type

# ########################### FILE HEADER ########################## #
# Checks for agents and networks, for users who write their own actor and
# critic classes. check_agent(agent) runs the agent's own methods (reset,
# act, transform_action_for_env, estimate_value, a short rollout into a
# buffer and a few updates) on observations sampled from its observation
# space, without an env, and raises AgentCheckError on the first problem.
# The parts it is made of (call_checked, check_hidden_state, check_actions,
# check_env_actions, check_no_shared_parameters, copy_parameters,
# check_parameters_changed) are separate functions, reused by
# check_multi_agent(spec, learners), the same checks for the learners of a
# MultiAgentSpec through the library's coordination (the wrappers and the
# multi-agent buffers). Nothing here imports the agents or the learners.
# ################################################################## #


class AgentCheckError(Exception):
    """A check of an agent or of its networks failed (the message says which)."""


def call_checked(description, function, *args, **kwargs):
    """
    function(*args, **kwargs), with the errors it raises re-raised as a
    AgentCheckError naming the call (description), the original error kept
    as its cause.
    """
    try:
        return function(*args, **kwargs)
    except AgentCheckError:
        raise
    except Exception as error:
        raise AgentCheckError(
            f"{description} raised {type(error).__name__}: {error}"
        ) from error


def check_hidden_state(hidden, batch_size, name="network"):
    """
    A hidden state is None (feedforward networks), a tensor with the batch on
    dimension 1 ([n_layers, batch, hidden], as GRU), or a list or tuple of
    them ((hx, cx), as LSTM): the recurrent buffers store it that way.
    """
    if hidden is None:
        return
    parts = hidden if isinstance(hidden, (list, tuple)) else [hidden]
    for part in parts:
        if not torch.is_tensor(part):
            raise AgentCheckError(
                f"The {name}'s hidden state must be None, a tensor or a list or "
                f"tuple of tensors, not {type(part).__name__}."
            )
        if part.dim() < 2 or part.shape[1] != batch_size:
            raise AgentCheckError(
                f"The {name}'s hidden state for {batch_size} sequences has shape "
                f"{tuple(part.shape)}: it must have the batch on dimension 1, as "
                f"[n_layers, {batch_size}, hidden]."
            )


def _one_hot_parts(space, start=0):
    """(start, size) of each one-hot part of a flat action of space."""
    space_type = get_space_type(space)
    if space_type == "Discrete":
        return [(start, int(space.n))]
    if space_type == "MultiDiscrete":
        parts = []
        for n in np.asarray(space.nvec).reshape(-1):
            parts.append((start, int(n)))
            start += int(n)
        return parts
    if space_type == "Tuple":
        parts = []
        for sub_space in space.spaces:
            parts += _one_hot_parts(sub_space, start)
            start += get_flat_dim(sub_space)
        return parts
    return []


def check_actions(actions, action_space, n_envs, one_hot=True):
    """
    Actions from act, for n_envs envs (None for a single env):
    - they are finite, of shape [action_dim] (or [n_envs, action_dim]),
      action_dim = get_action_dim(action_space), the size the buffers store;
    - if one_hot (actions converted by action_to_env), the Discrete and
      MultiDiscrete parts are one-hot or relaxed one-hot (sum to 1).
    """
    actions = np.asarray(actions)
    action_dim = get_action_dim(action_space)
    shape = (action_dim,) if n_envs is None else (n_envs, action_dim)
    if actions.shape != shape:
        raise AgentCheckError(
            f"act returned actions of shape {actions.shape}, expected {shape}: "
            f"the agents and buffers use flat actions of size {action_dim} "
            "(get_action_dim: one-hot Discrete parts, 0/1 MultiBinary, Box "
            "values, Tuple parts concatenated)."
        )
    if not np.all(np.isfinite(actions)):
        raise AgentCheckError(f"act returned non-finite actions: {actions}")
    if one_hot:
        for start, size in _one_hot_parts(action_space):
            part = actions[..., start : start + size]
            valid = (part >= -1e-5).all() and np.allclose(part.sum(-1), 1, atol=1e-4)
            if not valid:
                raise AgentCheckError(
                    f"The one-hot part at {start}:{start + size} of the actions "
                    f"is not a (relaxed) one-hot: {part}. Discrete parts must "
                    "be one-hot (or probabilities), or the actor must convert "
                    "its actions with its own transform_action_for_env."
                )


def check_env_actions(env_actions, action_space, n_envs):
    """
    Actions converted for the env (from transform_action_for_env), for n_envs
    envs (None for a single env): one per env, each in action_space.
    """
    if n_envs is None:
        per_env = [env_actions]
    elif isinstance(env_actions, tuple):
        per_env = list(zip(*env_actions))
    else:
        per_env = list(env_actions)
    if len(per_env) != (n_envs or 1):
        raise AgentCheckError(
            f"transform_action_for_env returned {len(per_env)} env actions for "
            f"{n_envs} envs."
        )
    for env_action in per_env:
        if isinstance(env_action, list):
            env_action = tuple(env_action)
        if not action_space.contains(env_action):
            raise AgentCheckError(
                f"transform_action_for_env returned {env_action!r}, which is "
                f"not in the action space {action_space}."
            )


def check_no_shared_parameters(networks):
    """
    No parameter is shared between networks ({name: module}); the same module
    under two names (e.g. TD3's critic and critic_1) counts once. Each network
    (actor, critic, targets, twin critics) needs its own modules: network
    classes and extractor factories must return a new module on each call.
    """
    owners, seen = {}, set()
    for name, network in networks.items():
        if id(network) in seen:
            continue
        seen.add(id(network))
        for param in network.parameters():
            owner = owners.setdefault(id(param), name)
            if owner != name:
                raise AgentCheckError(
                    f"The {owner} and the {name} share parameters. Each network "
                    "needs its own: a network class or an extractor factory "
                    "must return a new module on each call."
                )


def check_parameters_changed(before, network, name="network"):
    """
    Some parameter of network changed since before (a copy of its
    parameters, from copy_parameters): an update that changes nothing means a
    frozen or disconnected network (e.g. layers kept in a plain list, a
    detached output, a learning rate of 0).
    """
    after = dict(network.named_parameters())
    changed = any(not torch.equal(before[key], value) for key, value in after.items())
    if not changed:
        raise AgentCheckError(
            f"No parameter of the {name} ({type(network).__name__}) changed "
            "during the updates: check that its layers are registered "
            "(attributes or nn.ModuleList), that its output is not detached and "
            "that its learning rate is not 0."
        )


def _sample_obs(space, n_envs):
    """An observation for a single env, or a stack of n_envs."""
    if n_envs is None:
        return np.asarray(space.sample())
    return np.stack([np.asarray(space.sample()) for _ in range(n_envs)])


def copy_parameters(network):
    """A copy of the network's parameters, for check_parameters_changed."""
    return {k: v.detach().clone() for k, v in network.named_parameters()}


def check_agent(agent, n_steps=64, n_updates=4, seed=0):
    """
    Checks an agent built with custom networks (or the default ones) by running
    its own methods on observations sampled from its observation space, on a
    copy of the agent (the agent itself is not changed). Raises a
    AgentCheckError on the first problem, naming the check and the call:

    1. no parameter is shared between its networks;
    2. reset gives hidden states with the batch on dimension 1 (or None);
    3. act gives finite flat actions of size get_action_dim(action_space)
       (one per env for a vector agent), and new hidden states;
    4. transform_action_for_env gives actions in the action space (and,
       without the actor's own transform_action_for_env, Discrete parts are
       one-hot or relaxed one-hot);
    5. estimate_value gives one finite value per env;
    6. a rollout of n_steps (random rewards and episode ends) goes into the
       buffer the agent needs (on-policy or replay, recurrent when agent.rec),
       and n_updates updates give finite losses and change the actor and
       critic parameters.

    The buffer type comes from estimate_value: a Q-value critic
    (estimate_value(state, action, hidden)) means a replay buffer. With
    masking, all-ones action masks are used. Returns a summary: rec_actor,
    rec_critic, the action shape and the last losses. The check is seeded
    with seed; the global torch and NumPy random states are restored after.
    """
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng():
            return _check_agent(agent, n_steps, n_updates, seed)
    finally:
        np.random.set_state(numpy_state)


def _check_agent(agent, n_steps, n_updates, seed):
    """The checks of check_agent, on a copy of agent."""
    from rl_agents.buffers.buffer import OnPolicyBuffer
    from rl_agents.buffers.rec_buffer import RecOnPolicyBuffer
    from rl_agents.buffers.rec_replay_buffer import RecReplayBuffer
    from rl_agents.buffers.replay_buffer import ReplayBuffer

    agent = call_checked("Copying the agent (copy.deepcopy)", copy.deepcopy, agent)
    obs_space, action_space = agent.spec.observation_space, agent.spec.action_space
    n_envs = agent.spec.num_envs  # None for a single env
    batch_size = n_envs or 1
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs_space.seed(seed)
    rng = np.random.default_rng(seed)

    # 1. Shared parameters between the networks:
    networks = {
        name: value
        for name, value in vars(agent).items()
        if isinstance(value, torch.nn.Module)
    }
    check_no_shared_parameters(networks)

    # 2. Initial hidden states:
    h_actor, h_critic = call_checked(
        f"agent.reset({batch_size})", agent.reset, batch_size
    )
    check_hidden_state(h_actor, batch_size, "actor")
    check_hidden_state(h_critic, batch_size, "critic")

    # 3. and 4. Actions, and the actions for the env:
    action_dim = get_action_dim(action_space)
    action_mask = None
    if agent.masking:
        mask_shape = (action_dim,) if n_envs is None else (n_envs, action_dim)
        action_mask = np.ones(mask_shape, dtype=np.float32)
    own_transform = hasattr(agent.actor, "transform_action_for_env")
    obs = _sample_obs(obs_space, n_envs)
    for explore in [True, False]:
        action, next_h_actor = call_checked(
            f"agent.act(obs, hidden, action_mask, explore={explore})",
            agent.act,
            obs,
            hidden=h_actor,
            action_mask=action_mask,
            explore=explore,
        )
        check_hidden_state(next_h_actor, batch_size, "actor")
        check_actions(action, action_space, n_envs, not own_transform)
        env_action = call_checked(
            "agent.transform_action_for_env(action)",
            agent.transform_action_for_env,
            action,
        )
        check_env_actions(env_action, action_space, n_envs)

    # 5. Values (V(s) for on-policy agents, Q(s, a) for off-policy ones):
    q_critic = "action" in inspect.signature(agent.estimate_value).parameters
    value_args = (obs, action) if q_critic else (obs,)
    value, next_h_critic = call_checked(
        "agent.estimate_value", agent.estimate_value, *value_args, hidden=h_critic
    )
    check_hidden_state(next_h_critic, batch_size, "critic")
    if np.size(value) != batch_size or not np.all(np.isfinite(value)):
        raise AgentCheckError(
            f"estimate_value returned {value}: expected {batch_size} finite "
            "value(s), one per env."
        )

    # 6. Rollout into the buffer, then updates:
    on_policy = not q_critic
    spec = agent.spec
    if on_policy and agent.rec:
        buffer = RecOnPolicyBuffer(spec, sequence_length=4)
    elif on_policy:
        buffer = OnPolicyBuffer(spec)
    elif agent.rec:
        buffer = RecReplayBuffer(spec, capacity=10 * n_steps, sequence_length=4)
    else:
        buffer = ReplayBuffer(spec, capacity=10 * n_steps)

    for step in range(n_steps):
        action, next_h_actor = call_checked(
            "agent.act", agent.act, obs, hidden=h_actor, action_mask=action_mask
        )
        next_obs = _sample_obs(obs_space, n_envs)
        reward = rng.standard_normal(batch_size)
        done = rng.random(batch_size) < 0.1
        if n_envs is None:
            reward, done = float(reward[0]), bool(done[0])
        transition = {
            "observation": obs,
            "action": action,
            "reward": reward,
            "next_observation": next_obs,
            "done": done,
            "terminal": done,
            "action_mask": action_mask,
            "hidden_actor": h_actor,
        }
        if on_policy:
            value, next_h_critic = call_checked(
                "agent.estimate_value", agent.estimate_value, obs, hidden=h_critic
            )
            next_value, _ = call_checked(
                "agent.estimate_value",
                agent.estimate_value,
                next_obs,
                hidden=next_h_critic,
            )
            transition.update(
                value=value, next_value=next_value, hidden_critic=h_critic
            )
            h_critic = next_h_critic
        call_checked("buffer.push", buffer.push, **transition)
        obs, h_actor = next_obs, next_h_actor

    actor_before = copy_parameters(agent.actor)
    critic_before = copy_parameters(agent.critic)
    # On-policy agents update n_updates times on the rollout, off-policy ones
    # on n_updates batches (several, for TD3's delayed actor updates):
    if on_policy:
        batch = call_checked("buffer.sample()", buffer.sample)
    for _ in range(n_updates):
        if not on_policy:
            batch = call_checked("buffer.sample(16)", buffer.sample, 16)
        info = call_checked("agent.update(batch)", agent.update, batch)
        for key, loss in info.items():
            if not np.all(np.isfinite(np.asarray(loss, dtype=np.float64))):
                raise AgentCheckError(f"agent.update gave a non-finite {key}: {loss}")
    check_parameters_changed(actor_before, agent.actor, "actor")
    check_parameters_changed(critic_before, agent.critic, "critic")

    return {
        "rec_actor": agent.rec_actor,
        "rec_critic": agent.rec_critic,
        "action_shape": np.shape(action),
        "losses": info,
    }


def check_multi_agent(spec, learners, n_steps=64, n_updates=4, seed=0):
    """
    Checks the learners {group: learner} of a MultiAgentSpec (one per group:
    MAPPO, MAA2C, MADDPG, MATD3, MASAC or custom ones), as check_agent does
    for a single agent: through the library's coordination
    (OnPolicyWrapper or OffPolicyWrapper and the multi-agent buffers), on
    per-agent observations sampled from the spec's spaces, on a copy of the
    learners (they are not changed). For a wrapper:
    check_multi_agent(agent.spec, agent.learners). Raises a AgentCheckError
    on the first problem, naming the group or the agent:

    0. learners has one learner per group of spec, all on-policy (V critics,
       estimate_value(critic_observations, hidden)) or all off-policy (Q
       critics, estimate_value(critic_observations, critic_actions, hidden)),
       each with rec (whether its networks are recurrent);
    1. no parameter is shared between the networks of any learners;
    2. reset gives each group's hidden states with the group's agents on
       dimension 1 (or None);
    3. act gives each agent finite flat actions of its action space's size
       (Discrete parts one-hot or relaxed one-hot, without the actor's own
       transform_action_for_env), and transform_action_for_env actions in
       its action space;
    4. estimate_value gives one finite value per agent;
    5. a rollout of n_steps (random rewards, episodes ending for every agent
       together) goes into the buffer the learners need (OnPolicyBufferMA,
       ReplayBufferMA, or RecReplayBufferMA when a group is recurrent);
       off-policy learners' target_actions(batch) give finite actions shaped
       as the batch's actions; n_updates updates give finite losses and
       change each learner's actor and critic parameters.

    With a centralized critic and spec.state_space, the env state is sampled
    from it. With masking, all-ones action masks are used. Returns
    {"on_policy": bool, group: {rec_actor, rec_critic, losses}}. The check is
    seeded with seed; the global torch and NumPy random states are restored
    after.
    """
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng():
            return _check_multi_agent(spec, learners, n_steps, n_updates, seed)
    finally:
        np.random.set_state(numpy_state)


def _is_off_policy(learner, group):
    """
    Whether the learner's critic is a Q critic, from estimate_value: two
    required arguments (critic observations and actions) besides hidden.
    """
    estimate_value = getattr(learner, "estimate_value", None)
    if estimate_value is None:
        raise AgentCheckError(f"The learner of group {group!r} has no estimate_value.")
    required = [
        p
        for name, p in inspect.signature(estimate_value).parameters.items()
        if name != "hidden"
        and p.default is inspect.Parameter.empty
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return len(required) >= 2


def _check_finite_losses(info, group):
    for key, loss in info.items():
        if not np.all(np.isfinite(np.asarray(loss, dtype=np.float64))):
            raise AgentCheckError(
                f"The update of group {group!r} gave a non-finite {key}: {loss}"
            )


def _check_multi_agent(spec, learners, n_steps, n_updates, seed):
    """The checks of check_multi_agent, on a copy of the learners."""
    from rl_agents.buffers.multi_agent_buffers import (
        OnPolicyBufferMA,
        RecReplayBufferMA,
        ReplayBufferMA,
    )
    from rl_agents.multi_agent.wrappers import OffPolicyWrapper, OnPolicyWrapper

    # 0. One learner per group, of one kind:
    missing = [g for g in spec.groups if g not in learners]
    unknown = [g for g in learners if g not in spec.groups]
    if missing or unknown:
        raise AgentCheckError(
            f"learners must have one learner per group of spec {list(spec.groups)}: "
            f"missing {missing}, unknown {unknown}."
        )
    off_policy = {g: _is_off_policy(learner, g) for g, learner in learners.items()}
    if len(set(off_policy.values())) > 1:
        raise AgentCheckError(
            "The learners mix on-policy (V critic) and off-policy (Q critic) "
            f"learners ({off_policy}): no wrapper or buffer serves both."
        )
    on_policy = not next(iter(off_policy.values()))
    for group, learner in learners.items():
        if not hasattr(learner, "rec"):
            raise AgentCheckError(
                f"The learner of group {group!r} has no rec attribute: the "
                "wrappers and buffers read it (True when one of its networks is "
                "recurrent, i.e. init_state returns a hidden state)."
            )

    learners = call_checked(
        "Copying the learners (copy.deepcopy)", copy.deepcopy, dict(learners)
    )
    wrapper_class = OnPolicyWrapper if on_policy else OffPolicyWrapper
    agent = call_checked(
        f"{wrapper_class.__name__}(spec, learners=learners)",
        wrapper_class,
        spec,
        learners=learners,
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    for i, name in enumerate(spec.agents):
        spec.observation_spaces[name].seed(seed + i)
    use_state = spec.centralized_critic and spec.state_space is not None
    if use_state:
        spec.state_space.seed(seed + len(spec.agents))
    rng = np.random.default_rng(seed)
    group_of = {name: g for g, members in spec.groups.items() for name in members}

    def sample_obs():
        return {a: np.asarray(spec.observation_spaces[a].sample()) for a in spec.agents}

    def sample_state():
        return np.asarray(spec.state_space.sample()) if use_state else None

    # 1. Shared parameters between the networks of all the learners:
    networks = {
        f"{group}.{name}": value
        for group, learner in learners.items()
        for name, value in vars(learner).items()
        if isinstance(value, torch.nn.Module)
    }
    check_no_shared_parameters(networks)

    # 2. Initial hidden states, the group's agents as the batch:
    def check_group_hidden(hidden, name):
        if set(hidden) != set(spec.groups):
            raise AgentCheckError(
                f"The {name} hidden states have groups {sorted(hidden)}, not "
                f"{sorted(spec.groups)}."
            )
        for group, h in hidden.items():
            check_hidden_state(h, len(spec.groups[group]), f"{name} of group {group!r}")

    h_actor, h_critic = call_checked("reset()", agent.reset)
    check_group_hidden(h_actor, "actor")
    check_group_hidden(h_critic, "critic")

    # 3. Actions, and the actions for the env:
    masking = any(getattr(learner, "masking", False) for learner in learners.values())
    action_masks = None
    if masking:
        action_masks = {
            a: np.ones(get_action_dim(spec.action_spaces[a]), dtype=np.float32)
            for a in spec.agents
        }
    obs = sample_obs()
    for explore in [True, False]:
        actions, next_h_actor = call_checked(
            f"act(observations, hidden, action_masks, explore={explore})",
            agent.act,
            obs,
            hidden=h_actor,
            action_masks=action_masks,
            explore=explore,
        )
        check_group_hidden(next_h_actor, "actor")
        if set(actions) != set(spec.agents):
            raise AgentCheckError(
                f"act returned actions for {sorted(actions)}, not {sorted(spec.agents)}."
            )
        for name in spec.agents:
            learner = learners[group_of[name]]
            own_transform = hasattr(getattr(learner, "actor", None), "transform_action_for_env")
            try:
                check_actions(actions[name], spec.action_spaces[name], None, not own_transform)
            except AgentCheckError as error:
                raise AgentCheckError(f"Agent {name!r}: {error}") from None
        env_actions = call_checked(
            "transform_action_for_env(actions)", agent.transform_action_for_env, actions
        )
        for name in spec.agents:
            try:
                check_env_actions(env_actions[name], spec.action_spaces[name], None)
            except AgentCheckError as error:
                raise AgentCheckError(f"Agent {name!r}: {error}") from None

    # 4. Values (V for on-policy learners, Q(s, a) for off-policy ones):
    state = sample_state()

    def estimate_value(observations, hidden, actions=None, state=None):
        args = (observations,) if on_policy else (observations, actions)
        return call_checked(
            "estimate_value", agent.estimate_value, *args, state=state, hidden=hidden
        )

    values, next_h_critic = estimate_value(obs, h_critic, actions, state)
    check_group_hidden(next_h_critic, "critic")
    for name in spec.agents:
        value = values.get(name) if isinstance(values, dict) else None
        if value is None or np.size(value) != 1 or not np.all(np.isfinite(value)):
            raise AgentCheckError(
                f"estimate_value returned {value} for agent {name!r}: expected one "
                "finite value per agent."
            )

    # 5. Rollout into the buffer, then updates:
    recurrent = agent.recurrent
    if on_policy:
        buffer = OnPolicyBufferMA(spec, recurrent=recurrent, sequence_length=4)
    elif any(recurrent.values()):
        buffer = RecReplayBufferMA(spec, capacity=10 * n_steps, sequence_length=4)
    else:
        buffer = ReplayBufferMA(spec, capacity=10 * n_steps)

    for step in range(n_steps):
        actions, next_h_actor = call_checked(
            "act", agent.act, obs, hidden=h_actor, action_masks=action_masks
        )
        next_obs, next_state = sample_obs(), sample_state()
        rewards = {a: float(rng.standard_normal()) for a in spec.agents}
        done = bool(rng.random() < 0.1)
        step_data = {
            "state": state,
            "next_state": next_state,
            "action_masks": action_masks,
        }
        if on_policy:
            values, next_h_critic = estimate_value(obs, h_critic, state=state)
            next_values, _ = estimate_value(next_obs, next_h_critic, state=next_state)
            step_data.update(
                values=values,
                next_values=next_values,
                hidden_actor=h_actor,
                hidden_critic=h_critic,
            )
            h_critic = next_h_critic
        elif isinstance(buffer, RecReplayBufferMA):
            step_data["hidden_actor"] = h_actor
        call_checked(
            "buffer.push",
            buffer.push,
            obs,
            actions,
            rewards,
            next_obs,
            {a: done for a in spec.agents},
            {a: False for a in spec.agents},
            **step_data,
        )
        obs, state, h_actor = next_obs, next_state, next_h_actor

    if not on_policy:
        # The joint target actions come from each learner's target_actions:
        batches = call_checked("buffer.sample(16)", buffer.sample, 16)
        for group, learner in learners.items():
            batch = batches[group]
            with torch.no_grad():
                next_actions = call_checked(
                    f"target_actions(batch) of group {group!r} (it takes the "
                    "group's batch, see next_joint_actions)",
                    learner.target_actions,
                    batch,
                )
            if not torch.is_tensor(next_actions) or tuple(next_actions.shape) != tuple(
                batch.actions.shape
            ):
                shape = getattr(next_actions, "shape", type(next_actions).__name__)
                raise AgentCheckError(
                    f"target_actions of group {group!r} returned {shape}: expected "
                    f"a tensor shaped as the batch's actions {tuple(batch.actions.shape)}."
                )
            if not torch.isfinite(next_actions).all():
                raise AgentCheckError(
                    f"target_actions of group {group!r} returned non-finite actions."
                )

    before = {
        (group, name): copy_parameters(getattr(learner, name))
        for group, learner in learners.items()
        for name in ("actor", "critic")
        if isinstance(getattr(learner, name, None), torch.nn.Module)
    }
    # On-policy learners update n_updates times on the rollout, off-policy
    # ones on n_updates batches (several, for delayed actor updates):
    if on_policy:
        batches = call_checked("buffer.sample()", buffer.sample)
    for _ in range(n_updates):
        if not on_policy:
            batches = call_checked("buffer.sample(16)", buffer.sample, 16)
        info = call_checked("update(batches)", agent.update, batches)
        for group in spec.groups:
            _check_finite_losses(info[group], group)
    for (group, name), params in before.items():
        check_parameters_changed(
            params, getattr(learners[group], name), f"{name} of group {group!r}"
        )

    summary = {"on_policy": on_policy}
    for group, learner in learners.items():
        summary[group] = {
            "rec_actor": getattr(learner, "rec_actor", None),
            "rec_critic": getattr(learner, "rec_critic", None),
            "losses": info[group],
        }
    return summary
