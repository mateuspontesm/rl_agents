"""
Tests of Dreamer (model_based/dreamer.py) and DreamerRunner: the
lambda-returns, the posterior latents with is_first resets, the world-model
learning (the loss decreases), acting and updating with every action space
and actor option (relaxed, straight-through, REINFORCE; tanh-normal, normal,
truncated normal), images under the default CNN, saving and loading, the
argument errors, and short runs of the runner.

Needs torch. Run with `python tests/test_dreamer.py` or pytest.
"""

import gymnasium
import numpy as np
import torch

from rl_agents.buffers.sequence_buffer import SequenceReplayBuffer
from rl_agents.common.env_spec import EnvSpec
from rl_agents.model_based.dreamer import Dreamer
from rl_agents.runners.dreamer_runner import DreamerRunner, agent_action

VECTOR = gymnasium.spaces.Box(-1, 1, (4,), np.float32)
SMALL = {
    "stoch_size": 4,
    "deter_size": 8,
    "hidden_size": 8,
    "embed_size": 8,
    "actor_width": 8,
    "critic_width": 8,
    "horizon": 3,
}
SPACES = {
    "Discrete": gymnasium.spaces.Discrete(3),
    "MultiDiscrete": gymnasium.spaces.MultiDiscrete([2, 3]),
    "MultiBinary": gymnasium.spaces.MultiBinary(3),
    "Box": gymnasium.spaces.Box(-2, 2, (2,), np.float32),
}


def filled_buffer(spec, n_episodes=6, length=12, seed=0):
    """
    Episodes of a simple system: x' = 0.9 x + 0.1 * (action summary), reward
    -|x|, terminal at the end; random actions in the agents' format.
    """
    rng = np.random.default_rng(seed)
    spec.action_space.seed(seed)
    buffer = SequenceReplayBuffer(spec, capacity=500)
    obs_shape = spec.observation_space.shape
    for _ in range(n_episodes):
        x = rng.uniform(-1, 1, obs_shape).astype(spec.observation_space.dtype)
        buffer.add(x, is_first=True)
        for step in range(length):
            action = agent_action(spec.action_space.sample(), spec.action_space)
            if np.issubdtype(spec.observation_space.dtype, np.integer):
                x = rng.integers(0, 256, obs_shape).astype(np.uint8)
            else:
                x = np.clip(0.9 * x + 0.1 * action.mean(), -1, 1).astype(np.float32)
            buffer.add(x, action, -float(np.abs(x).mean()), is_terminal=step == length - 1)
    return buffer


def test_lambda_returns():
    """G_k = r + c ((1 - lambda) v_{k+1} + lambda G_{k+1}), G_H = v_H."""
    agent = Dreamer(EnvSpec(VECTOR, SPACES["Discrete"]), gae_lmb=0.5, **SMALL)
    rewards = torch.tensor([[[1.0], [2.0]]])
    values = torch.tensor([[[0.0], [10.0], [20.0]]])
    continues = torch.tensor([[[0.9], [0.5]]])
    returns = agent.lambda_returns(rewards, values, continues)
    g1 = 2.0 + 0.5 * (0.5 * 20.0 + 0.5 * 20.0)
    g0 = 1.0 + 0.9 * (0.5 * 10.0 + 0.5 * g1)
    assert torch.allclose(returns[0, :, 0], torch.tensor([g0, g1]))


def test_observe_resets_at_is_first():
    """
    The latent restarts where is_first: two chunks that differ only before an
    episode start give the same deterministic state from there on.
    """
    torch.manual_seed(0)
    agent = Dreamer(EnvSpec(VECTOR, SPACES["Box"]), **SMALL)
    obs = torch.randn(1, 6, 4).repeat(2, 1, 1)
    obs[1, :3] = torch.randn(3, 4)
    actions = torch.randn(2, 6, 2)
    actions[1, :3] = torch.randn(3, 2)
    is_first = torch.zeros(2, 6, 1)
    is_first[:, 0] = 1
    is_first[:, 3] = 1
    deter, stoch, posterior, prior = agent.observe(obs, actions, is_first)
    assert deter.shape == (2, 6, 8) and stoch.shape == (2, 6, 4)
    assert posterior.mean.shape == prior.mean.shape == (2, 6, 4)
    assert not torch.allclose(deter[0, 2], deter[1, 2])
    assert torch.allclose(deter[0, 3], deter[1, 3], atol=1e-6)


def test_learn_dynamics():
    """The world-model loss decreases; the latents come back detached."""
    torch.manual_seed(0)
    np.random.seed(0)
    spec = EnvSpec(VECTOR, SPACES["Box"])
    buffer = filled_buffer(spec)
    agent = Dreamer(spec, kl_free_nats=0.0, model_lr=3e-3, **SMALL)
    losses = []
    for _ in range(150):
        deter, stoch, info = agent.learn_dynamics(buffer.sample(8, 10))
        losses.append(info["loss_model"])
    assert np.all(np.isfinite(losses))
    assert {"loss_kl", "loss_recon", "loss_reward", "loss_continue"} <= set(info)
    assert np.mean(losses[-20:]) < np.mean(losses[:20]), (losses[:3], losses[-3:])
    assert deter.shape == (8, 10, 8) and not deter.requires_grad


def test_act_and_update():
    """
    Every action space and actor option: act gives an action in the agents'
    format (valid for the env after transform_action_for_env) and the hidden
    state; an update gives finite losses and changes the actor and critic.
    """
    cases = [
        ("Discrete", {"discrete_grad": "relaxed"}),
        ("Discrete", {"discrete_grad": "st"}),
        ("Discrete", {"discrete_grad": "reinforce"}),
        ("MultiDiscrete", {}),
        ("MultiBinary", {"discrete_grad": "relaxed"}),
        ("MultiBinary", {"discrete_grad": "reinforce"}),
        ("Box", {"continuous_dist": "tanh_normal"}),
        ("Box", {"continuous_dist": "normal"}),
        ("Box", {"continuous_dist": "trunc_normal"}),
        ("Discrete", {"use_continue": False, "return_norm": True}),
    ]
    for name, options in cases:
        case = (name, options)
        torch.manual_seed(0)
        space = SPACES[name]
        spec = EnvSpec(VECTOR, space)
        agent = Dreamer(spec, **SMALL, **options)
        hidden = agent.reset()
        for explore in [True, False]:
            action, new_hidden = agent.act(VECTOR.sample(), hidden, explore=explore)
            assert action.shape == (agent.action_size,), case
            assert space.contains(agent.transform_action_for_env(action)), case
            assert new_hidden[0].shape == (1, 8) and new_hidden[2].shape == (1, agent.action_size)
        actor = [p.detach().clone() for p in agent.actor.parameters()]
        critic = [p.detach().clone() for p in agent.critic.parameters()]
        info = agent.update(filled_buffer(spec).sample(4, 6))
        assert all(np.isfinite(v) for v in info.values()), (case, info)
        assert any(not torch.equal(a, p) for a, p in zip(actor, agent.actor.parameters())), case
        assert any(not torch.equal(c, p) for c, p in zip(critic, agent.critic.parameters())), case
        assert ("entropy" in info) == (name != "Box"), case


def test_images_and_saving():
    """uint8 images under the default CNN (target obs / 255 - 0.5); get/load_model."""
    torch.manual_seed(0)
    image = gymnasium.spaces.Box(0, 255, (3, 40, 40), np.uint8)
    spec = EnvSpec(image, SPACES["Discrete"])
    agent = Dreamer(spec, **SMALL)
    assert agent.image_target and agent.encoder.is_default_cnn
    info = agent.update(filled_buffer(spec, n_episodes=2, length=6).sample(2, 4))
    assert np.isfinite(info["loss_recon"])
    action, _ = agent.act(image.sample(), agent.reset())
    assert action.shape == (3,)

    other = Dreamer(spec, **SMALL)
    other.load_model(agent.get_model())
    for name in Dreamer.PARTS:
        for p, q in zip(getattr(agent, name).parameters(), getattr(other, name).parameters()):
            assert torch.equal(p, q), name


def test_errors():
    for build, message in [
        (lambda: Dreamer(EnvSpec(VECTOR, SPACES["Box"], num_envs=2), **SMALL), "single env"),
        (lambda: Dreamer(EnvSpec(VECTOR, SPACES["Discrete"]), discrete_grad="x"), "discrete_grad"),
        (lambda: Dreamer(EnvSpec(VECTOR, SPACES["Box"]), continuous_dist="x"), "continuous_dist"),
        (
            lambda: Dreamer(EnvSpec(VECTOR, SPACES["MultiBinary"]), discrete_grad="st"),
            "straight-through",
        ),
    ]:
        try:
            build()
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f"no error: {message}")


def test_runner():
    """Short runs on CartPole (relaxed and REINFORCE) and Pendulum."""
    cases = [
        ("CartPole-v1", {"discrete_grad": "relaxed"}),
        ("CartPole-v1", {"discrete_grad": "reinforce"}),
        ("Pendulum-v1", {}),
    ]
    for env_name, options in cases:
        runner = DreamerRunner(
            lambda: gymnasium.make(env_name),
            n_train_steps=400,
            agent_kwargs={**SMALL, **options},
            buffer_capacity=1000,
            n_eval_episodes=1,
            eval_every=200,
            batch_size=4,
            batch_length=8,
            seed_steps=150,
            train_every=50,
            updates_per_train=2,
            show_progress=False,
        )
        out = runner.run_train()
        assert len(out["eval_returns"]) == 2 and np.all(np.isfinite(out["eval_returns"]))
        assert len(out["infos"]) > 0 and len(out["train_returns"]) > 0, env_name
    # agent_action is the inverse of action_to_env:
    multi = gymnasium.spaces.MultiDiscrete([2, 3])
    assert np.allclose(agent_action(np.array([1, 2]), multi), [0, 1, 0, 0, 1])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("All Dreamer tests passed.")
