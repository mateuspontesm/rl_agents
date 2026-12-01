# rl_agents documentation

How to use the library: the buffers, the agents and their arguments, the networks, the multi-agent and model-based algorithms. The [README](README.md) presents the ideas, features and TODO list; the [reports](reports/README.md) the studies behind some design choices. This file will later be split into a `docs/` folder.

- [1. Buffer Definitions](#1-buffer-definitions)
- [2. Example of Algorithm: PPO](#2-example-of-algorithm-ppo)
- [3. Recurrent Details](#3-recurrent-details)
- [4. Building an agent: env spec, extractors or custom networks](#4-building-an-agent-env-spec-extractors-or-custom-networks)
- [5. Multi-agent](#5-multi-agent)
- [6. Model-based: MBPO and MAMBPO](#6-model-based-mbpo-and-mambpo)
- [7. Model-based: Dreamer](#7-model-based-dreamer)



## 1. Buffer Definitions:

The buffer keeps the information that will be used for training. 
The parameters for the **on-policy buffer** are:
```
gamma=0.9,
gae=False,
gae_lmb=0.5,
standardize_rewards=False,
shuffle=False,
```
* `gamma`: Discount Factor used for Return and Advantage calculation.
* `gae`: Flag to indicate if Generalized Advantage Estimation (GAE) is used.
* `gae_lmb`: Lambda value for GAE, for more information, look at the GAE Paper or TD-λ
* `standardize_rewards`: If rewards are normalized by subtracting the mean and dividing by the standard deviation.
* `shuffle`: If Batch samples are randomly shuffled or not.

For the **off-policy replay buffer**:
```
capacity=int(1e4),
demos=None,
n_step=1,
gamma=0.99,
```
* `capacity`: Buffer capacity, after it is reached the oldest samples will be replaced with the new ones.
* `demos`: List of demonstration transitions to be added to the buffer.
* `n_step`: Number of steps for the multi-step return calculation
* `gamma`: Discount factor of the environment. It is set only here: DDPG and TD3 read it from `batch.gammas` (`gamma**n` for n-step) and have no `gamma` argument.


The **recurrent buffer** samples are organized as (B, L, D), where B is the batch size, L is the sequence length and D is dimension of the data. The normal buffer batch dimension is (B, D). In case of shuffling, the dimension that is shuffled is the batch, or the B.

**Sequence replay buffer** (`SequenceReplayBuffer(spec, capacity=int(1e6))`, `rl_agents.buffers.sequence_buffer`, for world-model agents such as Dreamer): one row per observation with what led to it, `(obs_t, a_{t-1}, r_{t-1}, is_first, is_terminal)`, so each observation is stored once. An episode starts with `buffer.add(obs, is_first=True)`, then each step adds `buffer.add(next_obs, action, reward, is_terminal=terminal)` (a truncation needs nothing more: the next episode's `is_first` ends it). `sample(batch_size, length)` returns a `SequenceBatch` of `[B, length, ...]` chunks of consecutive rows: they may cross episodes (`is_first` marks where the latent restarts, so nothing is padded), never cross the write pointer, and start with `is_first`. Single env for now.

**Samples**: every buffer's `sample` returns a `Batch` (a dataclass in `rl_agents.common.transitions`) whose fields are read by name: `batch.observations`, `batch.actions`, `batch.rewards`, ... Fields a buffer does not produce are `None`: the on-policy buffers fill `values`, `next_values`, `returns` and `advantages`; the replay buffers `gammas` and `weights`; the recurrent buffers `h_actor` and `h_critic` (the hidden states at the start of each sequence). Fields can be reassigned before the update, e.g. `batch.rewards = batch.rewards / 10`.

## 2. Example of Algorithm: PPO

We give the example of the `__init__` of the PPO algorithm to illustrate some parameters:

```Python
class PPO:
    def __init__(
        self,
        spec,
        clip_grads=True,
        clip_grads_value=0.5,
        actor_lr=3e-4,
        critic_lr=3e-4,
        n_epochs=4,
        n_minibatches=4,
        normalize_adv=False,
        masking=False,
        clip_value=False,
        clip_coef=0.2,
        entropy_coef=0.01,
        optimizer=None,
        actor=None,
        actor_kwargs=None,
        critic=None,
        critic_kwargs=None,
    ):
```

* `spec`: the `EnvSpec` of the env: the spaces of a single env and the number of envs (see section 4).
* `clip_grads`: Flag to indicate if the Gradients are clipped.
* `clip_grads_value`: Value for gradient clipping.
* `actor_lr`: Learning rate of actor.
* `critic_lr`: Learning rate of critic.
* `epochs`: How many training epochs (times it goes through the Batch)
* `n_minibatches`: In how many minibatches is divided the batch.
* `normalize_adv`: If advantage normalization is applied or not.
* `masking`: If action masking is used.
* `clip_value`: If Value-Function clipping is applied in the critic loss calculation. Not to be confused with the Gradient Clipping.
* `clip_coef`: Coefficient of the clipping in the value-function.
* `entropy_coef`: Coefficient for the entropy term at the policy gradient (actor loss).
* `optimizer`: Optimizer to be used, if none it will default to Adam, otherwise a torch.optimizer class needs to be passed.
* `actor`, `critic`: the network classes, by default `StochasticActor` and `ValueCritic` (see section 4).
* `actor_kwargs`, `critic_kwargs`: the keyword arguments of the network classes. For the default ones (their defaults in brackets):
    * `actor_width` / `critic_width` (64): number of neurons of the hidden layers;
    * `rec` (False), `rec_type` ("gru" or "lstm"), `rec_first` (False): recurrent networks (see section 3). Each network chooses: a recurrent actor can have a feedforward critic, and the reverse (the data then comes in sequences, which the feedforward network processes without memory);
    * `d2rl` (False): D2RL, 4 hidden layers instead of 2;
    * `activation_func` ("relu"): activation of the hidden layers, "relu" or "tanh";
    * `actor_extractor` / `critic_extractor` (None), `cnn` (None), `normalize_images` (None): the encoder of the observations (see section 4).

```Python
agent = PPO(
    spec,
    actor_kwargs={"actor_width": 128, "rec": True},
    critic_kwargs={"critic_width": 256, "rec": True},
)
```


**DDPG and TD3 with relaxed actions** (Discrete, MultiDiscrete, MultiBinary; also MADDPG and MATD3) have two options for the actor loss: `actor_action="mode"` (default) evaluates `Q(s, a)` at the actor's probabilities, the deterministic action of the DDPG paper; `actor_action="sample"` at a relaxed sample, i.e. the action with its exploration noise, as MADDPG's code does (the reparameterized gradient of the noisy policy, SVG(0)). In a comparison on CartPole, Acrobot and LunarLander, `"sample"` had a lower Q overestimation and a stochastic policy as good as the greedy one; `"mode"` kept softer policies. `logit_reg` (default 0) adds MADDPG's regulariser `logit_reg * mean(logits^2)` on the actor's output layer (MADDPG uses 1e-3). Box actions are the same with both `actor_action` values.

**SAC** takes the same network arguments (`actor=`, `actor_kwargs`, `critic=`, `critic_kwargs`; default `SoftActor` and `QCritic`) and its temperature: `alpha` (0.2, the initial value), `auto_alpha` (True), `target_entropy` (None: `-action_dim` for Box, `target_entropy_factor` (0.2) times the maximum entropy for Discrete, MultiDiscrete and MultiBinary, see `default_target_entropy`), `alpha_lr`, and optional `min_alpha` / `max_alpha` bounds. Discrete spaces use relaxed actors (Gumbel-Softmax, as DDPG and TD3): the relaxed samples are stored and given to the critics, and the entropy term of the losses (what `-log π(a|s)` is for Box) is the exact entropy of the policy's categorical (Bernoulli for MultiBinary) distributions. The env executes the argmax of the relaxed sample, an exact sample of the categorical at any temperature (Gumbel-max trick), so this is the entropy of the executed policy, without the sampling noise and temperature bias of the relaxed sample's log probability. The 0.2 factor came from a sweep on CartPole, Acrobot, LunarLander and a MultiDiscrete CartPole (0.98, the usual discrete SAC value, did worse for nearly every variant); see `reports/discrete_sac.md` (option B4).

## 3. Recurrent Details:

For more information on this the following references may be of interest:


> DRQN: https://arxiv.org/abs/1507.06527  
> Reactor: https://openreview.net/pdf?id=rkHVZWZAZ (session 3.3 discusses the sampling of sequences from the replay buffer)  
>R2D2: https://openreview.net/pdf?id=r1lyTjAqYX (Probably the best way to understand the different ways of doing it)  
>Two discussions on this: https://www.reddit.com/r/reinforcementlearning/comments/p7uwdn/how_to_include_lstm_in_replaybased_rl_methods/ https://www.reddit.com/r/reinforcementlearning/comments/f69onv/rl_and_lstm_prctical_question/  
>This blog post published in ICRL has a section on LSTM implementation details: https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/


## 4. Building an agent: env spec, extractors or custom networks

Every agent (PPO, A2C, DDPG, TD3, SAC) and buffer is built from an `EnvSpec` (`rl_agents.common.env_spec`): the observation and action spaces of a single env and the number of envs (`None` for a single env). The agents' networks can be the default ones, the default ones after your own extractor, or your own classes. You write the training loop, so the environment does not need to follow the gym API.

**1. From an environment** (gym or gymnasium, single or vector): `EnvSpec.from_env` reads the spaces and the number of envs, once.

```Python
from rl_agents.common.env_spec import EnvSpec

spec = EnvSpec.from_env(env)
agent = PPO(spec)
buffer = OnPolicyBuffer(spec)
```

**2. From the spaces**, for simulators that are not gym environments. The spaces are those of a single env; `num_envs` makes it a vector env, whose inputs and outputs have a leading `[num_envs]` dimension:

```Python
spec = EnvSpec(obs_space, action_space, num_envs=8)
agent = TD3(spec)
buffer = ReplayBuffer(spec, n_step=3)
```

**3. With custom feature extractors**, to encode the observations with your own network (CNN, graph network, attention, ...) while the library builds the rest. Pass a factory for the actor and one for the critic (`actor_extractor` in `actor_kwargs`, `critic_extractor` in `critic_kwargs`): a callable that takes the observation space and returns a **new** `nn.Module` mapping observations `[N, *obs_shape]` (see **Observations** below) to features `[N, output_size]`, and **has an `output_size` attribute** (the size of the features, used to build the network after them). The extractor class itself is such a factory:

```Python
from functools import partial

import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """Features from [channels, height, width] observations."""

    def __init__(self, observation_space, output_size=64):
        super().__init__()
        channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, *observation_space.shape)).shape[-1]
        self.linear = nn.Sequential(nn.Linear(n_flat, output_size), nn.ReLU())
        self.output_size = output_size  # required: the size of the features

    def forward(self, obs):
        return self.linear(self.cnn(obs))


agent = PPO(
    spec,
    actor_kwargs={
        "actor_extractor": SmallCNN,                          # the class is a factory
        "actor_width": 64,                                    # network after the features
        "rec": True,                                          # recurrent if wanted
    },
    critic_kwargs={
        "critic_extractor": partial(SmallCNN, output_size=32),  # or with arguments
        "critic_width": 64,
        "rec": True,
    },
)
```

Each network is then: **extractor -> torso -> head** (see **Networks** below). The extractor is the network's encoder, followed by the torso configured as usual: an MLP, or the recurrent network (GRU/LSTM) if `rec`, with `actor_width` / `critic_width` units, `d2rl` and `rec_first`. The heads depend on the algorithm and the action space (one-hot categorical, Bernoulli, Gaussian or relaxed actions, V or Q values) and are built by the default networks. Some details:

* The extractor is feedforward: the recurrent layer is part of the torso after it, so a custom extractor also works with `rec=True`.
* Q-value critics (DDPG, TD3) see the features of the observation, and the action is concatenated after the extractor.
* The factory is called once per network (actor, critic, target networks, twin critics), and must return a new module each time. A lambda works too: `actor_kwargs={"actor_extractor": lambda space: MyEncoder(space, 128)}`.
* With `d2rl`, the skip connections concatenate the extracted features (not the raw observation).
* Saving: see **4. With custom networks** below.

**4. With custom networks**, when the default structure does not fit (e.g. an autoregressive or hybrid policy, a critic on a graph). Pass the classes as `actor=` and `critic=`, and their arguments as `actor_kwargs` and `critic_kwargs`. Each network (actor, critic, target networks, twin critics) is built as `cls(observation_space, action_space, **kwargs)`, so the classes take the spaces of a single env first; the default networks are built the same way (`StochasticActor` for PPO/A2C, `DeterministicActor` for DDPG/TD3, `ValueCritic` for PPO/A2C and `QCritic` for DDPG/TD3, in `rl_agents.models`). A network is an `nn.Module` with the methods the agent calls:

* actor: `init_state(batch_size)`, the initial hidden state (`None` if feedforward), and `act(state, hidden=None, action_mask=None, explore=False)`, which returns the actions `[batch, (seq_len,) action_dim]` in the agents' format (see **Actions**) and the new hidden state. PPO and A2C also call `get_log_prob_entropy(state, action, hidden=None, action_mask=None)`, which returns the log probabilities and entropies `[batch, (seq_len,) 1]` and the new hidden state;
* critic: `init_state(batch_size)` and `forward(state, hidden=None)`, the values `[batch, (seq_len,) 1]` and the new hidden state, or `forward(state, action, hidden=None)` for the Q-value critics of DDPG and TD3;
* observations arrive as `[batch, (seq_len,) *obs_shape]` (see **Observations**). `action_mask` is given only with `masking=True`;
* a network is recurrent when `init_state` returns a hidden state (`agent.rec_actor`, `agent.rec_critic`); when either is, the agent and buffers use sequences (`agent.rec`) and the other network receives `[batch, seq_len, ...]` too;
* each call of the class must return a new module (targets and twin critics are separate networks). The agent does not check the networks: a missing method raises when it is first called (see **Checking the networks** below);
* an actor with a `transform_action_for_env(action)` method converts its own actions for the env (e.g. index actions); otherwise `action_to_env` is used.

```Python
class MyActor(nn.Module):
    def __init__(self, observation_space, action_space, width=64):
        ...

    def init_state(self, batch_size=1):
        return None  # feedforward

    def act(self, state, hidden=None, action_mask=None, explore=False):
        ...
        return action, None

    def get_log_prob_entropy(self, state, action, hidden=None, action_mask=None):
        ...
        return log_prob, entropy, None


agent = PPO(spec, actor=MyActor, actor_kwargs={"width": 128})  # default critic
```

The default actor can also be subclassed or composed from the parts (see **Networks** below): `Actor(obs_shape, encoder, torso, head)` provides all the methods above.

**Checking the networks**: `check_agent(agent)` (in `rl_agents.common.checks`) runs the agent's own methods on observations sampled from its observation space, without an env, and raises an `AgentCheckError` naming the first problem (with the networks' own error as its cause). It works on a copy of the agent, and restores the global random state after:

1. no parameter is shared between the networks (actor, critic, targets, twin critics);
2. `reset` gives hidden states that are `None`, a tensor or a tuple of tensors with the batch on dimension 1 (`[layers, batch, hidden]`), as the recurrent buffers store them;
3. `act` (with and without exploration) gives finite flat actions of size `get_action_dim(action_space)`, one per env for a vector agent;
4. `transform_action_for_env` gives actions in the action space and, without the actor's own `transform_action_for_env`, the Discrete parts are one-hot or relaxed one-hot;
5. `estimate_value` gives one finite value per env;
6. after a short rollout into the buffer the agent needs (recurrent when `agent.rec`), a few `update` calls give finite losses and change the actor's and the critic's parameters.

```Python
from rl_agents.common.checks import check_agent

agent = PPO(spec, actor=MyActor, actor_kwargs={"width": 128})
check_agent(agent)  # raises AgentCheckError if something is wrong
```

For the multi-agent learners, `check_multi_agent(spec, learners)` (same module) runs the same checks for `{group: learner}` (one learner per group, all on-policy or all off-policy; for a wrapper, `check_multi_agent(agent.spec, agent.learners)`), through the library's coordination (the wrappers and the multi-agent buffers): no network shared between any learners, hidden states per group with the group's agents on dimension 1, finite actions per agent in its action space, one finite value per agent, off-policy learners' `target_actions(batch)` shaped as the batch's actions, then a rollout into `OnPolicyBufferMA`, `ReplayBufferMA` or `RecReplayBufferMA` and a few updates with finite losses that change each learner's actor and critic.

Saving: `get_model()` returns the actor's class, keyword arguments and weights (`"actor_class"`, `"actor_kwargs"`, `"state_dict"`). `load_actor(model, spec)` (in `rl_agents.single_agent.base_agent`) rebuilds the actor alone, e.g. for deployment, and `agent.load_actor_state(model["state_dict"])` loads the weights into an agent built the same way.

**Observations**: agents and buffers take observations exactly as the env returns them (single env or vector env), without transforming them: only the batch dimension is added (`format_obs`), giving `[batch, *obs_shape]` with `obs_shape = get_obs_shape(observation_space)`, the space's shape (both in `rl_agents.common.utils`).

* Observations keep their shape: an image `(C, H, W)` is stored in the buffers as `[..., C, H, W]` and reaches the networks as `[batch, (seq_len,) C, H, W]`.
* Values are not transformed: no one-hot encoding of discrete information and no normalization (no `/ 255` for images, except in the default CNN, see below). Pass observations in the form the networks should see, e.g. a `Box` vector `(b_1, b_2, d_1, d_2)` with the discrete part already one-hot. A `Discrete` observation reaches the network as its index (shape `(1,)`).
* Spaces without a shape (`Tuple`, `Dict`) are not supported yet.
* Without a custom extractor, observations must be flat (1-D), or images for the default CNN (below): the default networks take `[batch, num_states]`. Any other multi-dimensional observation raises `received observation shape ... does not match the network input` when the agent is built: pass an extractor, or reshape the observations in the env.
* An observation whose shape does not match its space raises the same error when passed to the agent or a buffer.
* With a custom extractor, nothing is flattened for it: it receives `[N, *obs_shape]`. Spatial data that is not an image, such as a sensing map `(H, W)` or a LIDAR grid `(C, H, W)`, should get a CNN extractor (for a 2D map, add the channel with `x.unsqueeze(1)`). The library does not guess which `Box` is spatial.
* An extractor that needs flat inputs (e.g. an MLP) flattens them itself, with `x.flatten(1)` in its `forward` (and sets `output_size` like any extractor).
* Buffers store integer observations (e.g. `uint8` images, `MultiBinary`, `Discrete` indices) in their own dtype, 4 times smaller than `float32`, and cast them to float when sampling. Float observations are stored as `float32`.

**Actions**: the agents and buffers use one format, a flat vector per env: one-hot for `Discrete` and `MultiDiscrete` (relaxed one-hot samples or probabilities for DDPG, TD3 and SAC), 0/1 for `MultiBinary`, and the values for `Box` (not clipped). `act` returns actions in this format and the buffers store them as they are; convert them for the env with `transform_action_for_env`:

```Python
action, h_actor = agent.act(obs, hidden=h_actor)
next_obs, reward, terminal, truncated, info = env.step(agent.transform_action_for_env(action))
buffer.push(observation=obs, action=action, ...)  # the agent's format, not the env's
```

* `transform_action_for_env` (or `action_to_env(action, action_space)` from `rl_agents.common.utils`) gives the index for `Discrete` (argmax, so relaxed one-hots work too), the index of each sub-space for `MultiDiscrete`, 0/1 for `MultiBinary` (threshold at 0.5), the values clipped to the bounds for `Box`, and a tuple for `Tuple` spaces. Vector envs get one entry per env.
* For `Box` spaces with the Gaussian actor, the clipped action goes to the env and the unclipped one to the buffer, so the log-probabilities match the sampled actions (as SB3). A `ClipAction` wrapper on the env changes nothing, since the actions are already in the bounds.
* Recurrent buffers pad the one-hot actions of padded steps with the first action of each sub-space (a valid one-hot, masked out of the losses by `traj_masks`).
* `agent.act_tensor(states, hidden=None, action_mask=None, explore=True)` is `act` for loops that stay in torch (e.g. model rollouts): it takes observation tensors already batched for the networks, `[N, *obs_shape]` on the agent's device, and returns the actions `[N, action_dim]` as a tensor, without formatting or conversion to numpy. `act` formats the observations, calls `act_tensor` and returns numpy arrays.
* DDPG and TD3 add their exploration noise in `act_tensor` (`noise`, from `rl_agents.common.noises`; on Box spaces both default to `NormalNoise(action_space, sigma=0.1)`, whose std is `sigma` times each dimension's half-range `(high - low) / 2`, i.e. the std in the normalized `[-1, 1]` space of the tanh actor, as TD3's 0.1). The noises work on action tensors, with a draw per row (per env of a vector env) from their own numpy generator (`noise.seed(seed)`; the runners seed it with `train_seed`, since `seed_everything` does not reach it: in your own loop, call `agent.noise.seed(seed)` for repeatable runs), clipped to the bounds. `OUNoise` (its `max_sigma`/`min_sigma` in the action's units) keeps one process per row; `agent.reset_noise()` restarts them at the start of episodes, or `agent.reset_noise(rows)` only those of the envs whose episode ended (the runners call it; `agent.reset` only gives hidden states, so evaluation episodes do not restart the training noise).

**Images: the default CNN**: without an extractor, image observations go through the CNN of the Nature DQN paper (as SB3's `NatureCNN`: three convolutions, then a linear layer to 512 features, all with ReLU), followed by the default network (MLP, or recurrent if `rec`) and the heads. The `cnn` argument of the default networks (in `actor_kwargs` and `critic_kwargs`) chooses when:

* `cnn=None` (default): for images by SB3's rule (`is_image_space`): 3-D `uint8` observations with bounds 0 and 255, e.g. a stack of Atari frames `(4, 84, 84)`.
* `cnn=True`: for any `(C, H, W)` or `(H, W)` observation (a channel is added), e.g. float images or a 2D map; `cnn=False`: never.
* Images are taken channels first, `(C, H, W)`, as in PyTorch. `(H, W, C)` images (Atari frames, `render()` of MuJoCo) must be transposed by the env or a wrapper, e.g. `gymnasium.wrappers.TransformObservation` with `np.transpose(obs, (2, 0, 1))`.
* `normalize_images` (also a network argument) divides the images by 255 inside the CNN. By default (`None`) it does so for `uint8` observations; pass `False` to keep the values as given (e.g. if you normalize them yourself), or `True` for float images in `[0, 255]`. `uint8` images are still stored as `uint8` in the buffers.
* The CNN needs images of at least 36x36. Smaller ones raise an error: design your own CNN and pass it as an extractor (see `SmallCNN` above).
* Each network (actor, critic, target networks, twin critics) gets its own CNN, and Q-value critics take the action after it. `cnn=True` with an extractor raises an error.

```Python
agent = PPO(spec)  # (4, 84, 84) uint8 frames: the default CNN
# float (3, 64, 64) images, then a GRU:
nets = {"cnn": True, "rec": True}
agent = PPO(spec, actor_kwargs=nets, critic_kwargs=nets)
```

**Networks**: the default actors and critics are built from the same parts, in `rl_agents.models`:

```
actor  = observation -> encoder -> torso -> head -> action
critic = observation -> encoder -> torso -> value layer -> value
         (QCritic: the action joins the encoded observation before the torso)
```

* Encoders (`models/base.py`) map observations `[N, *obs_shape]` to `[N, output_size]`: `FlatEncoder(obs_shape)` passes flat observations as they are (and raises for other shapes), `NatureCNN` encodes images, and a custom extractor is an encoder too. `make_encoder(observation_space, extractor, cnn, normalize_images)` picks the encoder of the default networks, and `encode(encoder, obs, obs_shape)` applies one to `[batch, (seq_len,) *obs_shape]` (merging the leading dimensions for it).
* Torsos (`models/base.py`): `BaseMLPNet(input_size, hidden_size, d2rl, activation_func)` or `BaseRecNet(input_size, hidden_size, d2rl, rec_type, rec_first, activation_func)`, without an output layer; `output_size` is the size of the features.
* `StochasticActor`, `DeterministicActor` and `SoftActor` (SAC) (`models/actors.py`) are an `Actor` with the encoder from `make_encoder`, a torso, and the default head for the action space (their `make_head`). `ValueCritic` and `QCritic` (`models/critics.py`) are an encoder, a torso and a linear layer to the value.
* Heads (`models/heads.py`), each with `action_size` and the same methods, `act(features, action_mask, explore)`, `evaluate(features, action, action_mask)` (log probability and entropy, `[batch, (seq_len,) 1]`, summed over the action's parts) and `act_and_evaluate(features, action_mask, explore)` (the action, its log probability and the entropy from one pass, for SAC). What is specific to a head (bounds, temperature) is given to its constructor:
    * `OneHotCategoricalHead(features_size, nvec)`: Discrete / MultiDiscrete, one-hot actions (PPO/A2C default);
    * `CategoricalHead(features_size, nvec)`: index actions, for custom actors (it converts its actions for the env itself);
    * `BernoulliHead`: MultiBinary (PPO/A2C default);
    * `GaussianHead`: Box, unbounded (PPO/A2C default); `TruncatedGaussianHead`: truncated to the bounds; `SquashedGaussianHead`: tanh-squashed (SAC);
    * The three Gaussian heads take `state_dependent_std=False` and `min_std=0.1`: with `state_dependent_std=True`, the std comes from the output layer (`softplus(.) + min_std`; the truncated head: mean `tanh(.)` in the bounds and std `2 sigmoid(./2) + min_std`, in the bounds' scale; the squashed head: mean `5 tanh(./5)`), as Dreamer's actors; the default keeps a learned `log_std`. Their samples are reparameterized (`rsample`).
    * `DeterministicHead`: Box, tanh scaled to the bounds (DDPG/TD3);
    * `RelaxedOneHotCategoricalHead`, `RelaxedBernoulliHead`: relaxed actions (DDPG/TD3/SAC), with a `temperature` attribute (1 by default; it can be changed during training, e.g. `agent.actor.head.temperature = 0.5`);
    * `StraightThroughOneHotHead`: Discrete / MultiDiscrete one-hot actions sampled with the straight-through estimator (hard one-hot forward, the probabilities' gradient backward; Dreamer's `st` option), with the categorical's exact log probability and entropy.
    * `TupleHead([head_1, head_2, ...])`: one head per part of a `Tuple` space, actions side by side and log probabilities summed. PPO and A2C build it for `Tuple` action spaces, e.g. `Tuple(Discrete(3), Box(-1, 1, (2,)))` for a hybrid action.
* `Actor` provides what the agents call: `act`, `get_log_prob_entropy`, `act_and_evaluate` and `init_state`. With `masking` (an agent argument), action masks are applied to the logits of the discrete heads; masks follow the layout of the actions.
* The parts can be combined by hand in a custom actor class, e.g. `Actor((8,), FlatEncoder((8,)), BaseRecNet(8, 64), TupleHead([OneHotCategoricalHead(64, [3]), GaussianHead(64, 2)]))`.
* TD3's target policy smoothing uses `perturb_action(action, action_space, noise_fn)` (`rl_agents.common.utils`): noise on the values (Box, clipped to the bounds) or on the logits of the relaxed actions, per part of the space.

## 5. Multi-agent

The multi-agent algorithms (`rl_agents.multi_agent`) use the per-agent dicts of PettingZoo's parallel API: observations, actions, rewards, terminations and truncations are `{agent_name: value}`. They are built from the same networks and buffers as the single-agent ones, but each algorithm is written in full in its own file (no inheritance from the single-agent agents).

* `MultiAgentSpec` describes the agents, shared by the wrapper, the buffer and the learners: the agent names (in a fixed order), their spaces, how they are grouped and what the critics see. Build it with `MultiAgentSpec.from_env(env, ...)` (a PettingZoo parallel env) or `MultiAgentSpec.build(observation_spaces, action_spaces, ...)`:
    * `parameter_sharing=False` (default): one group per agent, with its own networks. `True`: the agents with the same spaces share a group (`group_0`, `group_1`, ...). Or `{group: [agent names]}`, e.g. teams. A group's agents share one learner, whose batch dimension they are, and one buffer.
    * `centralized_critic=True` (default): the critics see the global state (MAPPO, MAA2C). `False`: each critic sees its agent's own observation (IPPO, IA2C).
    * `state_space`: the env's global state (`env.state()`). Without it, the global state is the agents' observations concatenated in agent order (they must be flat). `global_obs_id=True` appends a one-hot of the agent's index to the global state seen by the critics (off by default).
* Learners (`mappo.py`, `maa2c.py`): `MAPPO` and `MAA2C`, one per group, take and return one entry per agent of the group (`[num_agents, ...]`). Their networks are the single-agent ones (`StochasticActor`, `ValueCritic`, or custom classes with `actor=` / `critic=` and their kwargs); the critic is built on `spec.critic_observation_space(group)`. A learner is built as `MAPPO(spec, group, **kwargs)` and reads its group's spaces from the spec; `spec.group_spec(group)` is the group as a single-agent `EnvSpec` (its agents as the envs), as its buffers use it.
* `OnPolicyWrapper(spec, learner=MAPPO, learners=None, **learner_kwargs)` (`wrappers.py`) puts one learner per group behind per-agent dicts: `reset`, `act`, `estimate_value`, `transform_action_for_env`, `update`, `get_model`. `learners={group: learner}` gives some groups other learners (another algorithm, a frozen policy). It is a convenience, like the runners: the learners can be used directly with the functions of `multi_agent_utils` (`group_observations`, `ungroup`, `critic_observations`, ...).
* `OnPolicyBufferMA(spec, recurrent=agent.recurrent, ...)` (`buffers/multi_agent_buffers.py`) holds one single-agent on-policy buffer per group (recurrent for the groups whose networks are), and, with a centralized critic, a twin buffer per group for what the critic sees. `sample()` returns `{group: MultiAgentBatch}`: a `Batch` with `critic_observations`.
* Observations are not transformed by the agents: agent indicators come from a wrapper (`supersuit.agent_indicator_v0` for PettingZoo envs, `TupleToDict(env, agent_indicator=True)` for tuple envs). Every agent must be in the dicts at every step: for envs that remove agents, use `supersuit.black_death_v3`.
* Envs with one entry per agent in tuples (RWARE, LBF, the matrix games in `matrix_games.py`) are adapted with `TupleToDict(env)`: agents `agent_0, agent_1, ...`, and a single reward or done repeated for every agent.

```Python
from rl_agents.multi_agent.adapters import TupleToDict
from rl_agents.buffers.multi_agent_buffers import OnPolicyBufferMA
from rl_agents.multi_agent.multi_agent_utils import MultiAgentSpec
from rl_agents.multi_agent.wrappers import OnPolicyWrapper

env = TupleToDict(gymnasium.make("Foraging-8x8-2p-2f-v3"))
spec = MultiAgentSpec.from_env(env, parameter_sharing=True)
agent = OnPolicyWrapper(spec)  # MAPPO, centralized critic
buffer = OnPolicyBufferMA(spec, recurrent=agent.recurrent, gamma=0.99, gae=True)

observations, _ = env.reset(seed=0)
h_actor, h_critic = agent.reset()
for step in range(n_steps):
    actions, next_h_actor = agent.act(observations, h_actor)
    values, next_h_critic = agent.estimate_value(observations, hidden=h_critic)
    next_observations, rewards, terminations, truncations, _ = env.step(
        agent.transform_action_for_env(actions)
    )
    next_values, _ = agent.estimate_value(next_observations, hidden=next_h_critic)
    buffer.push(observations, actions, rewards, next_observations, terminations,
                truncations, values, next_values,
                hidden_actor=h_actor, hidden_critic=h_critic)
    ...  # next step; reset the env and hidden states at the end of an episode
    if (step + 1) % rollout == 0:
        agent.update(buffer.sample())
        buffer.reset()
```

With an env state, pass it to `estimate_value(observations, state=env.state(), ...)` and to `buffer.push(..., state=..., next_state=...)`; the spec needs the env's `state_space` (`from_env` reads it, or pass `state_space=...`), and a state given to a spec without one raises an error.

**Off-policy (MADDPG, MATD3, MASAC)**: `OffPolicyWrapper(spec, learner=MADDPG, ...)` and `ReplayBufferMA(spec, capacity=..., n_step=..., gamma=...)` (`buffers/multi_agent_buffers.py`), used as the on-policy ones (feedforward or recurrent networks):

* With a centralized critic, each critic is `Q(global state, joint action)`: the joint action is all agents' actions concatenated in agent order (`spec.joint_action_space`, `spec.action_slices`). `update` computes the joint actions of the sampled steps and the joint target actions at the next observations once (`joint_actions`, `next_joint_actions` in `multi_agent_utils`, from each learner's `target_actions`, smoothed for MATD3) and passes them to every learner. In the actor loss, an agent's new action replaces its part of the joint action, the others' come from the buffer (as in the MADDPG paper). With `centralized_critic=False`, the learners are IDDPG / ITD3.
* `ReplayBufferMA` holds one replay buffer per group (its agents as envs) and samples the same steps in every group; capacity counts steps. The global state is stored once per step. With `n_step > 1`, the agents' episodes must end together.
* Recurrent networks (`rec` in `actor_kwargs` / `critic_kwargs`; `agent.recurrent` is `{group: rec}`) use `RecReplayBufferMA(spec, capacity=..., sequence_length=..., gamma=...)`: one recurrent replay buffer per group, with each agent's hidden states, sampled at the same window starts in every group, so the windows, padding and `traj_masks` match. Pass the hidden states to `act` and push the ones used to act on each step (`buffer.push(..., hidden_actor=h_actor)`, `{group: hidden}`); restart them with `agent.reset()` at episode ends. An episode ends for every agent when any agent's ends (each agent keeps its own `terminal`). Each learner's `target_actions(batch)` starts the target actor from the stored hidden state, as recurrent DDPG / TD3 / SAC do.
* The learners are usable without the wrapper: `MATD3(spec, group, **kwargs)`, `learner.update(batch, joint_actions=..., next_joint_actions=...)` with the functions of `multi_agent_utils`; a group's learner can be another algorithm (`learners={group: learner}`) if it has `target_actions`.
* Exploration noise is per agent: `noise` is a noise class, built once per agent as `noise(action_space)` (`NormalNoise` for MADDPG and MATD3 by default, on Box spaces; `functools.partial(NormalNoise, sigma=0.2)` for other arguments); `reset_noise()` (learners and `OffPolicyWrapper`) restarts them at the start of episodes. MASAC explores by sampling its policy.
* `agent.act_tensor({group: observations})` acts on N steps of each group at once: tensors `[N * n_agents, *obs_shape]` on the device, rows step by step with the group's agents in order (the layout of `ReplayBufferMA`'s batches), returning `{group: [N * n_agents, action_dim]}` tensors, with each agent's noise on its rows (a draw per row). It is for loops that stay in torch, such as model rollouts. `ReplayBufferMA.push(..., t=t)` stores the optional episode step (common to the agents), sampled as `batch.t`, and `concat_batches` concatenates `MultiAgentBatch`es (critic observations included).
* MASAC has no target actor: the joint next actions are sampled from every learner's current policy (`target_actions`), and each learner's soft target uses its own log probability of its part of them. Its temperature arguments are SAC's (see below).
* The discount factor is a buffer argument (`ReplayBufferMA(spec, gamma=...)`, which fills `batch.gammas`), as for DDPG and TD3: the learners have no `gamma`.
* `estimate_value(observations, actions, state=..., hidden=...)` returns the values and the critic hidden states, as the on-policy wrapper.

```Python
agent = OffPolicyWrapper(spec, learner=MATD3)
buffer = ReplayBufferMA(spec, capacity=int(1e5), gamma=0.99)
actions, _ = agent.act(observations)
next_observations, rewards, terminations, truncations, _ = env.step(
    agent.transform_action_for_env(actions)
)
buffer.push(observations, actions, rewards, next_observations, terminations, truncations)
info = agent.update(buffer.sample(256))
```

**Runners**: `OnPolicyRunnerMA` and `OffPolicyRunnerMA` (`rl_agents.runners.multi_agent_runner`) are the simple loops for both, on PettingZoo-style parallel envs (tuple envs through `TupleToDict`). `spec_kwargs` go to `MultiAgentSpec.from_env`, `agent_kwargs` to the wrapper and its learners, `buffer_kwargs` to the buffer (`OnPolicyBufferMA`; `ReplayBufferMA`, or `RecReplayBufferMA` when a group is recurrent). With a centralized critic and the env's `state_space`, the critics see `env.state()`. An episode ends for every agent when any agent's ends, and an agent missing from the env's dicts raises (use `supersuit.black_death_v3`). The on-policy runner updates every `rollout_length` steps; the off-policy one `updates_per_step` times per step after `learning_starts`, restarts the noises at each episode and seeds them from `train_seed`, so a seeded run repeats. `run_train()` returns `train_returns` (an episode's return: the mean over agents of their summed rewards), `agent_returns` (per agent), `eval_returns` (greedy episodes), their steps, the last update info and the agent. Action masks are not passed: write your own loop for them.

```Python
from rl_agents.multi_agent.matd3 import MATD3
from rl_agents.runners.multi_agent_runner import OffPolicyRunnerMA

runner = OffPolicyRunnerMA(
    make_env,
    n_train_steps=100_000,
    learner=MATD3,
    spec_kwargs={"parameter_sharing": True},
    buffer_kwargs={"capacity": int(1e5), "gamma": 0.99},
    n_eval_episodes=5,
)
out = runner.run_train()
```

## 6. Model-based: MBPO and MAMBPO

`MBPO(spec, agent, ...)` (`rl_agents.model_based.mbpo`, [MBPO](https://arxiv.org/abs/1906.08253)) adds a learned model to any off-policy agent (SAC as in the paper, TD3 or DDPG): a `DynamicsEnsemble` (`rl_agents.models.dynamics`: probabilistic MLPs with elites) is fit on the real transitions, short rollouts of the agent's policy from real states fill a model buffer, and the agent is updated on batches mixing `real_ratio` real transitions with model ones. It uses the agent's `actor.act` (for the rollouts) and `update(batch)`; the training loop stays yours:

```Python
spec = EnvSpec.from_env(env)
agent = SAC(spec)
buffer = ReplayBuffer(spec, capacity=int(1e6), gamma=0.99)  # n_step=1
mbpo = MBPO(spec, agent, termination_fn=None, max_episode_steps=200, gamma=0.99)

obs, _ = env.reset()
t = 0  # the step's index in its episode
for step in range(n_steps):
    action, _ = agent.act(obs)
    next_obs, reward, terminal, truncated, _ = env.step(agent.transform_action_for_env(action))
    buffer.push(obs, action, reward, next_obs, terminal or truncated, terminal, t=t)
    obs, t = (env.reset()[0], 0) if terminal or truncated else (next_obs, t + 1)
    if step >= 5000:
        if step % 250 == 0:
            mbpo.train_model(buffer)  # fits the model on the whole buffer
            mbpo.rollout(buffer)      # fills mbpo.model_buffer
        for _ in range(20):
            mbpo.update(buffer, batch_size=256)
```

* The model predicts the observation change and the reward from the observation and the executed action (hard one-hots for relaxed discrete actions, clipped Box values); the model buffer stores the agent's own action format. Flat Box observations only; feedforward agents without action masks, with the default action format (an actor with its own `transform_action_for_env` raises, since the model would be fit on a different action than the env executes).
* Episode ends in the model: `termination_fn(obs, action, next_obs, t)` returns the terminated branches (numpy arrays; `t` is the episode step, so fixed-horizon tasks can end); without it, a learned done head (a binary output of the ensemble). `max_episode_steps` truncates the branches as the env's time limit (they end but still bootstrap); it needs `t`, an optional field of the replay buffer (`push(..., t=t)`, sampled as `batch.t`). To let the policy see the time, add it to the observation (`gymnasium.wrappers.TimeAwareObservation`).
* `rollout_length` (1, an attribute that can be scheduled), `rollout_batch_size` (100k), `real_ratio` (0.05), `model_kwargs` (the ensemble's architecture: `n_models`, `n_elites`, `width`, `n_layers`), `model_lr` and `weight_decays` (its optimizer, owned by MBPO), `fit_kwargs` (its training, `fit_dynamics` in `rl_agents.model_based.mbpo`, e.g. `holdout_metric="nll"`). The models have no learning functions: MBPO and MAMBPO train the ensemble with `fit_dynamics`.
* The rollouts act with `agent.act_tensor(obs, explore=True)`: SAC samples its policy, DDPG and TD3 add their exploration noise (a draw per branch). `OUNoise` raises, as its process follows an episode's steps: use `NormalNoise`, the default.
* `ModelBasedRunner(make_env, n_train_steps, algo="sac", ...)` (`rl_agents.runners.model_based_runner`) runs this loop, with `learning_starts`, `model_train_freq` and `updates_per_step`.

**Multi-agent: MAMBPO.** `MAMBPO(spec, agent, ...)` (`rl_agents.model_based.mambpo`, [MAMBPO](https://arxiv.org/abs/2103.03662)) is MBPO for the off-policy learners of an `OffPolicyWrapper` (MADDPG, MATD3, MASAC, or one per group): one centralized `DynamicsEnsemble` over the model state and the joint action is fit on the steps of a one-step `ReplayBufferMA`, rollouts of all the agents' policies (`agent.act_tensor`) go to `mambpo.model_buffer` (a `ModelReplayBufferMA`, sampled in `ReplayBufferMA`'s layout), and `update` mixes `real_ratio` real steps with model steps for `agent.update`:

```Python
agent = OffPolicyWrapper(spec, learner=MASAC)
buffer = ReplayBufferMA(spec, gamma=0.99)
mambpo = MAMBPO(spec, agent, termination_fn=None, max_episode_steps=200, gamma=0.99)
...
buffer.push(observations, actions, rewards, next_observations, terminations, truncations, t=t)
if step >= 5000:
    if step % 250 == 0:
        mambpo.train_model(buffer)
        mambpo.rollout(buffer)
    for _ in range(20):
        mambpo.update(buffer, batch_size=256)
```

* The model state is every agent's flat observation in agent order, then the env state when `spec.state_space` is set (with a centralized critic); the model predicts its change and one reward per agent from it and the joint executed action.
* `termination_fn(states, actions, next_states, t)` returns `[N]` (all agents) or `[N, n_agents]`; without it, a learned done head per agent. A branch ends at the first termination of any agent (the others' last steps are done, not terminal); `max_episode_steps` truncates them (it needs `t` in the buffer).
* Flat Box observations; feedforward learners without action masks, `OUNoise` or their own `transform_action_for_env` (checked).

## 7. Model-based: Dreamer

`Dreamer(spec, ...)` (`rl_agents.model_based.dreamer`, [Dreamer](https://arxiv.org/abs/1912.01603) with DreamerV2's continue model) learns a world model (an RSSM with a GRU deterministic state and a Gaussian stochastic state, an observation encoder and decoder, reward and continue models, `rl_agents.models.world_models`) from chunks of a `SequenceReplayBuffer`, and an actor and a critic on trajectories imagined in it:

```Python
agent = Dreamer(EnvSpec.from_env(env))
buffer = SequenceReplayBuffer(EnvSpec.from_env(env))
obs, _ = env.reset()
buffer.add(obs, is_first=True)
hidden = agent.reset()
action, hidden = agent.act(obs, hidden)
next_obs, reward, terminal, truncated, _ = env.step(agent.transform_action_for_env(action))
buffer.add(next_obs, action, reward, is_terminal=terminal)
...
info = agent.update(buffer.sample(batch_size=16, length=50))
```

* Observations: flat (an MLP encoder and decoder), images under the default CNN (`NatureCNN` and its mirror decoder, reconstructing `obs / 255 - 0.5`), or an extractor with its `decoder(observation_space, latent_size)` factory.
* Actor: a library `Actor` on the latent `[h, z]` with a library head. Discrete actions: `discrete_grad="relaxed"` (default, Gumbel-Softmax samples backpropagated through the imagined dynamics, as DDPG/TD3/SAC use relaxed actions), `"st"` (straight-through one-hot samples) or `"reinforce"` (hard samples, REINFORCE on the advantages), with an entropy bonus (`actor_entropy`, 1e-3); see `reports/dreamer_discrete_actions.md`. Box actions: `continuous_dist="tanh_normal"` (default), `"normal"` or `"trunc_normal"`, with a state-dependent std.
* `return_norm=True` divides the actor objective by DreamerV3's return scale (off by default; pair it with a smaller `actor_entropy`).
* `DreamerRunner(make_env, n_train_steps, agent_kwargs=..., seed_steps=..., train_every=..., updates_per_train=..., batch_size=..., batch_length=...)` (`rl_agents.runners.dreamer_runner`) runs this loop. Single env; feedforward networks.
