"""
Tests of the multi-agent parts that need no networks: MultiAgentSpec and its
groups, the dict <-> group functions, TupleToDict, the matrix games,
OnPolicyBufferMA (rows, returns, the critic's state, recurrent sequences),
ReplayBufferMA (groups sampled at the same steps, the state stored once),
RecReplayBufferMA (the same windows in every group, hidden states per agent)
and the joint actions (also of sequences).

Run with `python tests/test_multi_agent_buffers.py` or pytest.
"""

import gymnasium
import numpy as np
import torch

from rl_agents.buffers.buffer import OnPolicyBuffer
from rl_agents.multi_agent.adapters import TupleToDict
from rl_agents.buffers.multi_agent_buffers import (
    OnPolicyBufferMA,
    RecReplayBufferMA,
    ReplayBufferMA,
)
from rl_agents.common.env_spec import EnvSpec
from rl_agents.common.transitions import concat_batches
from rl_agents.multi_agent.matrix_games import create_climbing_game
from rl_agents.multi_agent.multi_agent_utils import (
    MultiAgentSpec,
    critic_observations,
    global_state,
    group_joint_actions,
    group_observations,
    group_values,
    joint_actions,
    ungroup,
    ungroup_env_actions,
)

BOX = gymnasium.spaces.Box(-1, 1, (3,))
BOX_2 = gymnasium.spaces.Box(-1, 1, (2,))
DISCRETE = gymnasium.spaces.Discrete(4)


def make_spec(**kwargs):
    """Three agents: a and b alike, c with another observation space."""
    observation_spaces = {"a": BOX, "b": BOX, "c": BOX_2}
    action_spaces = {"a": DISCRETE, "b": DISCRETE, "c": DISCRETE}
    return MultiAgentSpec.build(observation_spaces, action_spaces, **kwargs)


def sample_observations(rng):
    return {
        "a": rng.uniform(-1, 1, 3).astype(np.float32),
        "b": rng.uniform(-1, 1, 3).astype(np.float32),
        "c": rng.uniform(-1, 1, 2).astype(np.float32),
    }


def test_groups():
    assert make_spec().groups == {"a": ["a"], "b": ["b"], "c": ["c"]}
    assert make_spec(parameter_sharing=True).groups == {
        "group_0": ["a", "b"],
        "group_1": ["c"],
    }
    teams = {"team": ["b", "a"], "solo": ["c"]}
    assert make_spec(parameter_sharing=teams).groups == teams
    # A group as a single-agent EnvSpec, its agents as the envs:
    group_spec = make_spec(parameter_sharing=teams).group_spec("team")
    assert group_spec == EnvSpec(BOX, DISCRETE, num_envs=2)
    for groups in [{"team": ["a", "c"], "solo": ["b"]}, {"team": ["a", "b"]}]:
        try:
            make_spec(parameter_sharing=groups)
        except ValueError:
            continue
        raise AssertionError(f"accepted {groups}")


def test_group_functions():
    rng = np.random.default_rng(0)
    spec = make_spec(parameter_sharing=True)
    observations = sample_observations(rng)
    grouped = group_observations(spec, observations)
    assert grouped["group_0"].shape == (2, 3) and grouped["group_1"].shape == (1, 2)
    assert np.array_equal(grouped["group_0"][1], observations["b"])
    back = ungroup(spec, grouped)
    assert all(np.array_equal(back[a], observations[a]) for a in observations)
    rewards = group_values(spec, {"a": 1.0, "b": 2.0, "c": 3.0})
    assert rewards["group_0"].tolist() == [1.0, 2.0]
    # Env actions of Tuple spaces are tuples of parts, one entry per agent:
    env_actions = ungroup_env_actions(
        spec,
        {
            "group_0": (np.array([0, 1]), np.array([[5.0], [6.0]])),
            "group_1": np.array([2]),
        },
    )
    assert env_actions["b"][0] == 1 and env_actions["b"][1][0] == 6.0
    assert env_actions["c"] == 2
    # A missing agent is a clear error:
    try:
        group_observations(spec, {"a": observations["a"], "c": observations["c"]})
    except KeyError as error:
        assert "black_death" in str(error)
    else:
        raise AssertionError("a missing agent was accepted")


def test_global_state():
    rng = np.random.default_rng(0)
    observations = sample_observations(rng)
    concatenated = np.concatenate([observations[a] for a in ["a", "b", "c"]])
    spec = make_spec()
    assert spec.global_state_space.shape == (8,)
    assert np.allclose(global_state(spec, observations), concatenated)
    # With the agent's index appended:
    spec = make_spec(parameter_sharing=True, global_obs_id=True)
    assert spec.critic_observation_space("group_0").shape == (11,)
    rows = critic_observations(spec, "group_0", observations)
    assert rows.shape == (2, 11)
    assert np.allclose(rows[:, :8], concatenated)
    assert rows[0, 8:].tolist() == [1, 0, 0] and rows[1, 8:].tolist() == [0, 1, 0]
    # An env state:
    state_space = gymnasium.spaces.Box(-1, 1, (5,))
    spec = make_spec(state_space=state_space)
    state = np.arange(5, dtype=np.float32)
    assert np.allclose(critic_observations(spec, "a", observations, state), state)
    # A state needs the spec's state_space:
    try:
        global_state(make_spec(), observations, state)
    except ValueError as error:
        assert "state_space" in str(error)
    else:
        raise AssertionError("a state without state_space was accepted")
    # Without a centralized critic, each agent's own observation:
    spec = make_spec(parameter_sharing=True, centralized_critic=False)
    assert spec.critic_observation_space("group_1") == BOX_2
    rows = critic_observations(spec, "group_0", observations)
    assert np.allclose(rows[1], observations["b"])
    # The concatenated observations must be flat:
    image = gymnasium.spaces.Box(0, 1, (2, 2))
    try:
        MultiAgentSpec.build({"a": image}, {"a": DISCRETE})
    except ValueError as error:
        assert "flat" in str(error)
    else:
        raise AssertionError("non-flat observations concatenated")


def test_tuple_to_dict():
    env = TupleToDict(create_climbing_game(ep_length=3))
    assert env.possible_agents == ["agent_0", "agent_1"]
    assert env.observation_space("agent_0").shape == (6,)
    observations, infos = env.reset(seed=0)
    assert set(observations) == {"agent_0", "agent_1"} and set(infos) == set(
        observations
    )
    for t in range(3):
        observations, rewards, terminations, truncations, _ = env.step(
            {"agent_0": 0, "agent_1": 0}
        )
        assert rewards == {"agent_0": 11.0, "agent_1": 11.0}
        assert not any(terminations.values())
        assert all(truncations.values()) == (t == 2)
    assert observations["agent_1"].tolist() == [1, 0, 0, 1, 0, 0]
    # Agent indicators, as supersuit.agent_indicator_v0:
    env = TupleToDict(create_climbing_game(ep_length=3), agent_indicator=True)
    assert env.observation_space("agent_1").shape == (8,)
    observations, _ = env.reset()
    assert observations["agent_1"][-2:].tolist() == [0, 1]


def test_on_policy_buffer():
    """
    Each group's rows are its agents' steps, agent by agent in time order,
    with the returns of each agent's rewards and the critic's state per row,
    as a single-agent buffer with one env per agent.
    """
    rng = np.random.default_rng(0)
    spec = make_spec(parameter_sharing=True)
    buffer = OnPolicyBufferMA(spec, gamma=0.9)
    reference = OnPolicyBuffer(EnvSpec(BOX, DISCRETE), gamma=0.9)
    observations = sample_observations(rng)
    states = []
    for t in range(6):
        next_observations = sample_observations(rng)
        actions = {a: np.eye(4, dtype=np.float32)[t % 4] for a in spec.agents}
        rewards = {"a": float(t), "b": 10.0 * t, "c": -1.0}
        done = t == 2
        terminations = {a: done for a in spec.agents}
        truncations = {a: False for a in spec.agents}
        values = {a: 0.5 for a in spec.agents}
        buffer.push(
            observations,
            actions,
            rewards,
            next_observations,
            terminations,
            truncations,
            values,
            values,
        )
        reference.push(
            observations["b"],
            actions["b"],
            rewards["b"],
            next_observations["b"],
            done,
            0.5,
            0.5,
            terminal=done,
        )
        states.append(global_state(spec, observations))
        observations = next_observations
    batches = buffer.sample()
    batch = batches["group_0"]
    assert batch.observations.shape == (12, 3)
    assert batch.critic_observations.shape == (12, 8)
    # Agent b's rows (the second agent of the group) match a single-agent buffer:
    expected = reference.sample()
    assert torch.allclose(batch.returns[6:], expected.returns)
    assert torch.allclose(batch.observations[6:], expected.observations)
    # The critic's state of each row is the global state of its step:
    assert np.allclose(batch.critic_observations[:6].numpy(), np.stack(states))
    assert np.allclose(batch.critic_observations[6:].numpy(), np.stack(states))
    assert batches["group_1"].observations.shape == (6, 2)
    buffer.reset()
    assert len(buffer) == 0


def test_rec_on_policy_buffer():
    """Recurrent groups: the critic's rows are cut into the same sequences."""
    rng = np.random.default_rng(1)
    spec = make_spec(parameter_sharing=True)
    buffer = OnPolicyBufferMA(
        spec, recurrent={"group_0": True, "group_1": False}, sequence_length=2
    )
    observations = sample_observations(rng)
    for t in range(5):
        next_observations = sample_observations(rng)
        actions = {a: np.eye(4, dtype=np.float32)[0] for a in spec.agents}
        dones = {"a": t == 1, "b": t == 3, "c": False}
        buffer.push(
            observations,
            actions,
            {a: 1.0 for a in spec.agents},
            next_observations,
            dones,
            {a: False for a in spec.agents},
            {a: 0.0 for a in spec.agents},
            {a: 0.0 for a in spec.agents},
        )
        observations = next_observations
    batch = buffer.sample()["group_0"]
    assert batch.observations.dim() == 3 and batch.critic_observations.dim() == 3
    assert batch.observations.shape[:2] == batch.critic_observations.shape[:2]
    # Each real step's critic row is the concatenation, whose first 3 values
    # are agent a's observation; agent a's rows are the first sequences:
    real = batch.traj_masks[..., 0] > 0
    obs_a = batch.critic_observations[..., :3][real]
    assert obs_a.shape[0] == 10  # 5 steps x 2 agents
    assert batch.h_actor is None


def step_observations(t):
    """Observations that encode the step t and the agent (a: t, b: t + 0.5, c: -t)."""
    return {
        "a": np.full(3, t, np.float32),
        "b": np.full(3, t + 0.5, np.float32),
        "c": np.full(2, -t, np.float32),
    }


def test_replay_buffer():
    """
    Each group's rows of a sampled step are its agents at that step, the same
    steps in every group, with the global state of the step (stored once).
    """
    np.random.seed(0)
    spec = make_spec(parameter_sharing=True, global_obs_id=True)
    buffer = ReplayBufferMA(spec, capacity=8)
    one_hot = lambda i: np.eye(4, dtype=np.float32)[i]
    for t in range(12):  # wraps around the capacity of 8 steps
        buffer.push(
            step_observations(t),
            {"a": one_hot(0), "b": one_hot(1), "c": one_hot(2)},
            {"a": float(t), "b": float(t), "c": float(t)},
            step_observations(t + 1),
            {a: False for a in spec.agents},
            {a: False for a in spec.agents},
        )
    assert len(buffer) == 8
    batches = buffer.sample(5)
    shared, solo = batches["group_0"], batches["group_1"]
    assert shared.observations.shape == (10, 3) and solo.observations.shape == (5, 2)
    steps = solo.rewards.reshape(-1)
    assert np.allclose(-solo.observations[:, 0], steps)
    # Rows go step by step, the group's agents in order:
    assert np.allclose(shared.observations[0::2, 0], steps)
    assert np.allclose(shared.observations[1::2, 0], steps + 0.5)
    assert np.allclose(shared.rewards.reshape(5, 2)[:, 0], steps)
    # The critic sees the global state of the step, with the agent's index:
    for row, (t, agent) in enumerate(
        [(t, agent) for t in steps for agent in ["a", "b"]]
    ):
        state = global_state(spec, step_observations(int(t)))
        next_state = global_state(spec, step_observations(int(t) + 1))
        index = np.eye(3)[spec.agents.index(agent)]
        assert np.allclose(
            shared.critic_observations[row], np.concatenate([state, index])
        )
        assert np.allclose(shared.next_critic_observations[row, :8], next_state)
    assert np.allclose(solo.critic_observations[:, -3:], np.eye(3)[[2] * 5])

    # Joint actions of the sampled steps, in agent order, repeated per agent:
    joint = joint_actions(spec, {g: b.actions for g, b in batches.items()})
    assert joint.shape == (5, 12)
    assert np.allclose(joint[0], np.concatenate([one_hot(0), one_hot(1), one_hot(2)]))
    assert group_joint_actions(spec, joint, "group_0").shape == (10, 12)
    assert spec.action_slices == {"a": (0, 4), "b": (4, 8), "c": (8, 12)}

    # Without a centralized critic, no state is stored:
    spec = make_spec(centralized_critic=False)
    buffer = ReplayBufferMA(spec, capacity=8)
    assert buffer.state_buffer is None


def test_replay_buffer_n_step():
    """n-step returns per agent, with the state n steps ahead."""
    np.random.seed(0)
    spec = make_spec()
    buffer = ReplayBufferMA(spec, capacity=20, n_step=3, gamma=0.5)
    for t in range(6):
        buffer.push(
            step_observations(t),
            {a: np.eye(4, dtype=np.float32)[0] for a in spec.agents},
            {"a": 1.0, "b": 2.0, "c": 0.0},
            step_observations(t + 1),
            {a: False for a in spec.agents},
            {a: False for a in spec.agents},
        )
    assert len(buffer) == 4  # 6 steps - (3 - 1) filling the n-step window
    batch = buffer.sample(4)["b"]
    assert np.allclose(batch.rewards, 2.0 * (1 + 0.5 + 0.25))
    assert np.allclose(batch.gammas, 0.125)
    # The next state is 3 steps ahead of the state:
    first_obs_a = batch.critic_observations[:, 0]
    assert np.allclose(batch.next_critic_observations[:, 0], first_obs_a + 3)


def test_replay_buffer_episode_step_and_concat():
    """
    t (the episode step, common to the agents) is sampled on every agent's
    row; concat_batches keeps MultiAgentBatch and its critic observations,
    and joint actions still line up after concatenating every group.
    """
    np.random.seed(0)
    spec = make_spec(parameter_sharing=True)
    buffer = ReplayBufferMA(spec, capacity=20)
    for t in range(10):
        buffer.push(
            step_observations(t),
            {a: np.eye(4, dtype=np.float32)[t % 4] for a in spec.agents},
            {a: float(t) for a in spec.agents},
            step_observations(t + 1),
            {a: False for a in spec.agents},
            {a: False for a in spec.agents},
            t=t,
        )
    batches = buffer.sample(4)
    for group, batch in batches.items():
        # The rewards are the step: t is the same on every agent's row:
        assert np.allclose(batch.t, batch.rewards), group
    try:
        buffer.push(
            step_observations(0),
            {a: np.eye(4, dtype=np.float32)[0] for a in spec.agents},
            {a: 0.0 for a in spec.agents},
            step_observations(1),
            {a: False for a in spec.agents},
            {a: False for a in spec.agents},
        )
    except ValueError as error:
        assert "t" in str(error)
    else:
        raise AssertionError("no error for a push without t")

    first, second = buffer.sample(4), buffer.sample(3)
    joined = {g: concat_batches([first[g], second[g]]) for g in first}
    shared = joined["group_0"]
    assert type(shared).__name__ == "MultiAgentBatch"
    assert shared.observations.shape == (14, 3)
    assert shared.critic_observations.shape[0] == 14
    assert np.allclose(shared.critic_observations[8:], second["group_0"].critic_observations)
    joint = joint_actions(spec, {g: b.actions for g, b in joined.items()})
    expected = np.concatenate(
        [
            joint_actions(spec, {g: b.actions for g, b in first.items()}),
            joint_actions(spec, {g: b.actions for g, b in second.items()}),
        ]
    )
    assert np.allclose(joint, expected)
    # One type only:
    plain = buffer.buffers["group_1"].sample(2)
    try:
        concat_batches([plain, second["group_1"]])
    except ValueError as error:
        assert "one type" in str(error)
    else:
        raise AssertionError("no error for mixed batch types")


def fill_rec_buffer(buffer, spec, lengths):
    """
    Episodes of the given lengths. At global step g: observations as
    step_observations(g), rewards the step in the episode, group_0's actor
    hidden state 10 g + agent index (group_1 is feedforward: no hidden). The
    episodes end by c's termination only (a and b neither terminate nor
    truncate).
    """
    one_hot = lambda i: np.eye(4, dtype=np.float32)[i]
    g = 0
    for length in lengths:
        for k in range(length):
            last = k == length - 1
            hidden = np.stack([np.full(4, 10 * g), np.full(4, 10 * g + 1)])[None]
            buffer.push(
                step_observations(g),
                {"a": one_hot(0), "b": one_hot(1), "c": one_hot(g % 4)},
                {a: float(k) for a in spec.agents},
                step_observations(g + 1),
                {"a": False, "b": False, "c": last},
                {a: False for a in spec.agents},
                hidden_actor={"group_0": hidden.astype(np.float32), "group_1": None},
            )
            g += 1


def test_rec_replay_buffer():
    """
    The same windows in every group and for the state: the same steps,
    padding and traj_masks; windows stay in one episode, which ends for every
    agent when one agent's ends (c's termination; only c's terminal is set);
    each agent's stored hidden state at the window start; critic observations
    per time step; joint actions of sequences.
    """
    np.random.seed(0)
    spec = make_spec(parameter_sharing=True, global_obs_id=True)
    buffer = RecReplayBufferMA(spec, capacity=12, sequence_length=4)
    fill_rec_buffer(buffer, spec, [5, 7, 2, 5])  # 19 steps: wraps around 12
    assert len(buffer) == 12
    batches = buffer.sample(10)
    shared, solo = batches["group_0"], batches["group_1"]
    assert shared.observations.shape == (20, 4, 3) and solo.observations.shape == (10, 4, 2)
    masks = solo.traj_masks[..., 0].numpy()
    assert np.allclose(shared.traj_masks[0::2, :, 0], masks)
    assert np.allclose(shared.traj_masks[1::2, :, 0], masks)
    assert (masks.sum(1) < 4).any() and (masks.sum(1) == 4).any()  # the 2-step episode
    # The same global steps in every group, and the state's:
    steps = -solo.observations[..., 0].numpy()
    assert np.allclose(shared.observations[0::2, :, 0], steps * masks)
    assert np.allclose(shared.observations[1::2, :, 0], (steps + 0.5) * masks)
    assert np.allclose(shared.critic_observations[0::2, :, 0], steps * masks)
    assert np.allclose(solo.critic_observations[:, :, 6], -steps * masks)
    # The agent index at every time step:
    assert np.allclose(shared.critic_observations[1::2, :, -3:], np.eye(3)[1])
    assert shared.critic_observations.shape == (20, 4, 11)
    # One episode per window: consecutive steps and episode steps (rewards):
    rewards = solo.rewards[..., 0].numpy()
    both = masks[:, 1:] * masks[:, :-1]
    assert np.allclose(np.diff(steps, axis=1) * both, both)
    assert np.allclose(np.diff(rewards, axis=1) * both, both)
    assert np.allclose(shared.rewards[0::2, :, 0], rewards)
    # Only c terminates; its episode end is everyone's:
    assert np.allclose(shared.terminals, 0)
    ends = solo.terminals[..., 0]
    assert ends.sum() > 0 and np.allclose(shared.dones[0::2, :, 0], ends)
    # Hidden states at the window starts, per agent; none for group_1:
    start = steps[:, 0]
    assert shared.h_actor.shape == (1, 20, 4)
    assert np.allclose(shared.h_actor[0, 0::2, 0], 10 * start)
    assert np.allclose(shared.h_actor[0, 1::2, 0], 10 * start + 1)
    assert solo.h_actor is None and shared.h_critic is None

    # Joint actions of sequences: [steps, T, joint] and per agent row:
    joint = joint_actions(spec, {g: b.actions for g, b in batches.items()})
    assert joint.shape == (10, 4, 12)
    assert np.allclose(joint[..., 4:8], shared.actions[1::2])
    assert np.allclose(joint[..., 8:], solo.actions)
    assert group_joint_actions(spec, joint, "group_0").shape == (20, 4, 12)

    # Whole episodes: windows from an episode's first step, padded alike:
    buffer = RecReplayBufferMA(spec, capacity=30, sequence_length=-1)
    fill_rec_buffer(buffer, spec, [5, 2, 7, 5])
    batches = buffer.sample(6)
    solo, shared = batches["group_1"], batches["group_0"]
    assert np.allclose(solo.rewards[:, 0], 0)
    lengths = np.asarray(solo.traj_masks[..., 0].sum(1))
    assert set(lengths.tolist()) <= {5.0, 2.0, 7.0}
    assert solo.observations.shape[1] == lengths.max()
    assert np.allclose(shared.traj_masks[0::2], solo.traj_masks)
    assert np.allclose(shared.critic_observations[0::2, :, 0], -solo.observations[..., 0])


def run_all():
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("All multi-agent buffer tests passed.")


if __name__ == "__main__":
    run_all()
