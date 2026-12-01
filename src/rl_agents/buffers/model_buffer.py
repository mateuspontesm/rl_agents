import torch

from rl_agents.common.transitions import Batch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ModelReplayBuffer:
    """
    First-in first-out storage of model-generated one-step transitions (see
    MBPO): add takes any number of rows at once (the branches still running
    at a rollout step), sample returns a uniformly sampled Batch with the
    same fields as ReplayBuffer's (action masks are zeros, gammas are gamma,
    weights and traj_masks are ones). Rows are kept as tensors on the device.
    """

    def __init__(self, obs_dim, action_dim, capacity, gamma=0.99, device=DEVICE):
        self.capacity = int(capacity)
        self.gamma = gamma
        self.device = device
        sizes = {
            "observations": obs_dim,
            "actions": action_dim,
            "rewards": 1,
            "next_observations": obs_dim,
            "terminals": 1,
            "dones": 1,
        }
        self._storage = {
            name: torch.zeros(self.capacity, size, device=device)
            for name, size in sizes.items()
        }
        self.idx = 0
        self.length = 0

    def __len__(self):
        return self.length

    def add(self, observations, actions, rewards, next_observations, terminals, dones):
        """
        Adds rows [n, dim] (rewards, terminals and dones [n, 1]); the oldest
        rows are overwritten when full.
        """
        rows = {
            "observations": observations,
            "actions": actions,
            "rewards": rewards,
            "next_observations": next_observations,
            "terminals": terminals,
            "dones": dones,
        }
        n = len(observations)
        if n > self.capacity:  # keep the last rows only
            rows = {k: v[-self.capacity :] for k, v in rows.items()}
            n = self.capacity
        idxs = (self.idx + torch.arange(n, device=self.device)) % self.capacity
        for name, value in rows.items():
            value = torch.as_tensor(value, dtype=torch.float32, device=self.device)
            self._storage[name][idxs] = value.reshape(n, -1)
        self.idx = (self.idx + n) % self.capacity
        self.length = min(self.length + n, self.capacity)

    def sample(self, batch_size):
        """Uniformly sampled Batch of batch_size rows (with replacement)."""
        idxs = torch.randint(self.length, (batch_size,), device=self.device)
        rows = {name: value[idxs] for name, value in self._storage.items()}
        ones = torch.ones(batch_size, 1, device=self.device)
        return Batch(
            observations=rows["observations"],
            actions=rows["actions"],
            rewards=rows["rewards"],
            next_observations=rows["next_observations"],
            dones=rows["dones"],
            terminals=rows["terminals"],
            action_masks=torch.zeros_like(rows["actions"]),
            traj_masks=ones,
            gammas=ones * self.gamma,
            weights=ones.clone(),
        )


def model_state_layout(spec, with_state=False):
    """
    The layout of a multi-agent model state (see MAMBPO): every agent's flat
    observation concatenated in agent order, then the env's flat state if
    with_state. Returns ({agent: (start, end)}, (start, end) of the state or
    None, the total size).
    """
    from rl_agents.common.utils import get_obs_shape

    slices, start = {}, 0
    for agent in spec.agents:
        shape = get_obs_shape(spec.observation_spaces[agent])
        if len(shape) != 1:
            raise ValueError(
                f"The model state needs flat observations: {agent} has {shape}."
            )
        slices[agent] = (start, start + shape[0])
        start += shape[0]
    state_slice = None
    if with_state:
        shape = get_obs_shape(spec.state_space)
        if len(shape) != 1:
            raise ValueError(f"The model state needs a flat env state, not {shape}.")
        state_slice = (start, start + shape[0])
        start += shape[0]
    return slices, state_slice, start


class ModelReplayBufferMA:
    """
    First-in first-out storage of model-generated multi-agent steps (see
    MAMBPO), as tensor rows on the device, one row per step: the model state
    (every agent's observation in agent order, then the env state if
    with_state, see model_state_layout), the joint action (the agents'
    actions in their own format, concatenated in agent order), one reward,
    terminal and done per agent, and the next model state. add takes any
    number of steps at once.

    sample returns {group: MultiAgentBatch} in ReplayBufferMA's layout: rows
    step by step, the group's agents in order, with the critic observations
    of a centralized critic (the env state, or the observations
    concatenated, repeated per agent with the agent index if global_obs_id).
    Action masks are zeros, gammas are gamma, weights and traj_masks ones.
    """

    def __init__(self, spec, capacity, gamma=0.99, with_state=False, device=DEVICE):
        from rl_agents.common.utils import get_action_dim

        self.spec = spec
        self.capacity = int(capacity)
        self.gamma = gamma
        self.device = device
        self.obs_slices, self.state_slice, self.state_dim = model_state_layout(
            spec, with_state
        )
        self.action_slices = spec.action_slices
        n_agents = len(spec.agents)
        action_dim = sum(get_action_dim(spec.action_spaces[a]) for a in spec.agents)
        sizes = {
            "states": self.state_dim,
            "actions": action_dim,
            "rewards": n_agents,
            "next_states": self.state_dim,
            "terminals": n_agents,
            "dones": n_agents,
        }
        self._storage = {
            name: torch.zeros(self.capacity, size, device=device)
            for name, size in sizes.items()
        }
        self.idx = 0
        self.length = 0

    def __len__(self):
        """Number of steps stored."""
        return self.length

    def add(self, states, actions, rewards, next_states, terminals, dones):
        """
        Adds steps: model states [n, state_dim], joint actions [n,
        joint_action_dim], and rewards, terminals and dones [n, n_agents];
        the oldest steps are overwritten when full.
        """
        rows = {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "next_states": next_states,
            "terminals": terminals,
            "dones": dones,
        }
        n = len(states)
        if n > self.capacity:  # keep the last steps only
            rows = {k: v[-self.capacity :] for k, v in rows.items()}
            n = self.capacity
        idxs = (self.idx + torch.arange(n, device=self.device)) % self.capacity
        for name, value in rows.items():
            value = torch.as_tensor(value, dtype=torch.float32, device=self.device)
            self._storage[name][idxs] = value.reshape(n, -1)
        self.idx = (self.idx + n) % self.capacity
        self.length = min(self.length + n, self.capacity)

    def global_states(self, states):
        """
        The global state of model states [n, state_dim] (what a centralized
        critic sees before the agent index): the env state if stored, else the
        observations concatenated in agent order (as global_state).
        """
        if self.state_slice is not None:
            return states[:, self.state_slice[0] : self.state_slice[1]]
        end = max(e for _, e in self.obs_slices.values())
        return states[:, :end]

    def group_rows(self, values, slices, group):
        """
        Per-agent columns of step rows [n, dim] (slices: {agent: (start,
        end)}) as the group's rows [n * n_agents, part_dim], step by step,
        the agents in order.
        """
        parts = [values[:, slices[a][0] : slices[a][1]] for a in self.spec.groups[group]]
        return torch.stack(parts, dim=1).reshape(-1, parts[0].shape[-1])

    def sample(self, batch_size):
        """{group: MultiAgentBatch} of batch_size steps (with replacement)."""
        from rl_agents.buffers.multi_agent_buffers import MultiAgentBatch, critic_rows

        idxs = torch.randint(self.length, (batch_size,), device=self.device)
        rows = {name: value[idxs] for name, value in self._storage.items()}
        spec = self.spec
        agent_columns = {a: (i, i + 1) for i, a in enumerate(spec.agents)}
        batches = {}
        for group, members in spec.groups.items():
            n_rows = batch_size * len(members)
            actions = self.group_rows(rows["actions"], self.action_slices, group)
            ones = torch.ones(n_rows, 1, device=self.device)
            critic, next_critic = None, None
            if spec.centralized_critic:
                critic = critic_rows(spec, self.global_states(rows["states"]), group)
                next_critic = critic_rows(
                    spec, self.global_states(rows["next_states"]), group
                )
            batches[group] = MultiAgentBatch(
                observations=self.group_rows(rows["states"], self.obs_slices, group),
                actions=actions,
                rewards=self.group_rows(rows["rewards"], agent_columns, group),
                next_observations=self.group_rows(
                    rows["next_states"], self.obs_slices, group
                ),
                dones=self.group_rows(rows["dones"], agent_columns, group),
                terminals=self.group_rows(rows["terminals"], agent_columns, group),
                action_masks=torch.zeros_like(actions),
                traj_masks=ones,
                gammas=ones * self.gamma,
                weights=ones.clone(),
                critic_observations=critic,
                next_critic_observations=next_critic,
            )
        return batches
