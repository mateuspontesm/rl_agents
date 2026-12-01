# Introduction:

This project contains the implementation of multiple RL algorithms, single-agent, multi-agent and model-based, with normal feedforward networks and recurrent networks.

The library gives the agents, buffers and networks, and leaves the training loop to you: it is made for simulators that may not follow the gym API. The agents take numpy observations and return numpy actions, the buffers store what you push, and `update(batch)` trains on what you sample. Simple runners are included for the common cases. How to use each part is in [DOCUMENTATION.md](DOCUMENTATION.md).

The implementation includes:
1. D2RL (skip connections) -> https://arxiv.org/abs/2010.09163
2. LSTM and GRU recurrent models, chosen per network (a recurrent actor can have a feedforward critic, and the reverse)
3. Generalized Advantage Estimation -> https://arxiv.org/abs/1506.02438
4. Action-masking -> https://arxiv.org/abs/2006.14171
5. Policies for every action space: one-hot Categorical (Discrete, MultiDiscrete), Bernoulli (MultiBinary), Gaussian, truncated Gaussian and squashed (tanh) Gaussian (Box), relaxed Gumbel-Softmax and straight-through one-hot, and Tuple spaces (one head per part).
6. One action format for every agent and buffer: a flat vector with the discrete parts one-hot, converted for the env by `transform_action_for_env`.
7. Adjustable learning rates for annealing.
8. Support for episodes of different lengths in recurrent implementation.
9. Prioritized Replay Buffer -> https://arxiv.org/abs/1511.05952
10. N-Step returns for off-policy methods -> https://arxiv.org/abs/1901.07510
11. Buffer can handle demonstrations (Imitation learning) -> https://arxiv.org/abs/1707.08817
12. Recurrent replay with stored hidden states (R2D2's stored-state strategy) -> https://openreview.net/pdf?id=r1lyTjAqYX
13. Custom networks: every network is an encoder, a torso and a head; your own feature extractor or network classes can replace any part, and image observations get the Nature DQN CNN by default -> https://www.nature.com/articles/nature14236
14. A network checker (`check_agent`, `check_multi_agent`) that runs an agent's own methods on sampled data and names the first problem.
15. Vectorized environments for the single-agent algorithms.
16. Discrete actions for DDPG, TD3 and SAC through relaxed (Gumbel-Softmax) actors -> https://arxiv.org/abs/1611.01144, with TD3's target smoothing on the logits and SAC's exact policy entropy (see the [reports](reports/README.md)).
17. Multi-agent learning on the PettingZoo parallel API: parameter sharing by groups of agents, centralized critics on the global state, recurrent learners -> https://pettingzoo.farama.org/
18. Model-based learning: MBPO's probabilistic ensembles and short model rollouts for any off-policy agent, and Dreamer's world model with learning in imagination.

## Algorithms:
* A2C:  https://arxiv.org/abs/1602.01783
* PPO:  https://arxiv.org/abs/1707.06347
* DDPG: https://arxiv.org/abs/1509.02971
* TD3:  https://arxiv.org/abs/1802.09477
* SAC:  https://arxiv.org/abs/1812.05905 (relaxed actors for the discrete spaces)
* Multi-agent: MAPPO (https://arxiv.org/abs/2103.01955), MAA2C, MADDPG (https://arxiv.org/abs/1706.02275), MATD3 and MASAC, with IPPO / IA2C / IDDPG / ITD3 / ISAC as their independent versions
* MBPO: https://arxiv.org/abs/1906.08253 (around DDPG, TD3 or SAC), and MAMBPO, its multi-agent version (a centralized model around the multi-agent off-policy learners)
* Dreamer: https://arxiv.org/abs/1912.01603 (with DreamerV2's continue model, https://arxiv.org/abs/2010.02193)

## Ideas behind the library:

* **You keep the training loop.** Agents and buffers are built from an `EnvSpec` (the spaces of one env and the number of envs), not from an env object, so any simulator works. Runners are only a convenience.
* **Data as it comes.** Observations keep their shape and dtype (images stay uint8 in the buffers); the agents only add the batch dimension. Actions have one flat format everywhere.
* **Networks from parts.** Encoder -> torso -> head: change the extractor, the torso (MLP or GRU/LSTM, D2RL) or the whole network class, for the actor and the critic separately. The heads own the action distributions.
* **Recurrence per network.** Each network is recurrent or not; the recurrent buffers store the hidden states, so training starts each sequence from the state the agent had.
* **Models do not learn.** The networks and models only compute; each algorithm owns its losses, optimizers and fitting.
* **Multi-agent algorithms written in full.** MAPPO, MADDPG, MASAC, ... are complete copies of their single-agent versions on the same networks and buffers, and tests check that one agent gives exactly the single-agent algorithm.
* **Design choices backed by studies.** Where an algorithm differs from its paper (discrete SAC, discrete DDPG, Dreamer's discrete actions, the exploration noise, MBPO's model), the [reports](reports/README.md) give the comparison behind the choice.

## Limitations:

Some of the limitations which can be improved:

* Vectorized environments for the single-agent algorithms only; the multi-agent algorithms and Dreamer take a single env.
* Recurrent implementation assumes episodic tasks for Off-Policy Methods.
* Multi-agent: every agent must be present at every step (`supersuit.black_death_v3` for envs that remove agents), and the agents' episodes end together.
* Tuple and Dict observations are not supported yet; DDPG, TD3 and SAC do not take Tuple action spaces yet.

## Requirements:
The list of requirements:
```
    numpy
    gym==0.25
    gymnasium
    torch
    tqdm
    scipy
```
For multi-agent envs, `pettingzoo` (and `supersuit` for its wrappers).

## Documentation and reports:

* [DOCUMENTATION.md](DOCUMENTATION.md): the buffers, the agents and their arguments, building networks, the multi-agent and model-based algorithms, with examples.
* [reports/](reports/README.md): the studies behind design choices.

For recurrent networks in RL, the following references may be of interest:

> DRQN: https://arxiv.org/abs/1507.06527  
> Reactor: https://openreview.net/pdf?id=rkHVZWZAZ (session 3.3 discusses the sampling of sequences from the replay buffer)  
>R2D2: https://openreview.net/pdf?id=r1lyTjAqYX (Probably the best way to understand the different ways of doing it)  
>Two discussions on this: https://www.reddit.com/r/reinforcementlearning/comments/p7uwdn/how_to_include_lstm_in_replaybased_rl_methods/ https://www.reddit.com/r/reinforcementlearning/comments/f69onv/rl_and_lstm_prctical_question/  
>This blog post published in ICRL has a section on LSTM implementation details: https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/

# TODO List

## General:
- [x] Clean up self.act for each algorithm
- [x] Get initial hidden state in buffer instead of agent
- [ ] Infer vectorized environment from dimensions instead of checking from object
- [x] Clean up policy class inference: instead of if elses use a dictionary
- [ ] Update PPO and A2C to separate critic and actor updates like DDPG and TD3
- [x] Handle One hot categorical padding in buffer instead of learner.
- [x] Unify recurrent and FF algorithms:
    - [x] Change recurrent init hidden state to be handled in networks instead of algorithm (when it is not passed, init based on batch_size)
    - [x] Unify Recurrent and FF models (generate fake hidden for MLP methods)
    - [x] Update all algorithms:
        - [x] PPO
        - [x] MAPPO
        - [x] A2C
        - [x] MAA2C
        - [x] DDPG
        - [x] MADDPG
        - [x] TD3
        - [x] MATD3
- [ ] Update Dict args to be more generic
- [ ] Create Policy Executor
- [x] Add continuous Gaussian policy
- [x] Add off-policy replay buffer
- [x] Add support for vectorized environments
- [ ] Add target entropy annealing for SAC (https://arxiv.org/abs/2112.02852)
- [x] Go through all code and improve comments
- [x] Create tests
- [ ] Check why Categorical and OneHotCategorical results differ after some time. (not MultiCategorical for some reason, wtf)
- [x] Network checker: a utility the user calls on custom networks before training (`check_agent` in `rl_agents.common.checks`)

## Buffers:
- [x] Change transitions from NamedTuple to dataclass
- [x] Code Multi-Agent recurrent replay buffer (`RecReplayBufferMA`)
- [x] On-policy buffer
- [x] Episodic on-policy buffer
- [x] Sequence on-policy buffer
- [x] Off-policy buffer:
      - [x] Standard
      - [x] N-step
      - [x] Prioritized
- [ ] Episodic Off-policy buffer:
      - [x] Standard
      - [x] N-step
      - [ ] Prioritized:
      Our replay prioritization differs from that of Ape-X in that we use a mixture of max and mean absolute n-step TD-errors δi over the sequence: p = η maxi δi + (1 − η)¯δ. We set η and the priority exponent to 0.9. This more aggressive scheme is motivated by our observation that averaging over long sequences tends to wash out large errors, thereby compressing the range of priorities and
      limiting the ability of prioritization to pick out useful experience.
- [ ] Sequence off-policy buffer:
      - [x] Standard
      - [x] N-step
      - [ ] Prioritized
      - [ ] R2D2 (n-step + prioritized + burn in)

## Multi-Agent:
- [x] Parameter sharing by groups (`MultiAgentSpec`), on-policy learners on the new networks and buffers (MAPPO, MAA2C, IPPO, IA2C)
- [x] Action masks per agent
- [x] MADDPG / MATD3 (and the independent versions) on the new stack, with aligned replay sampling
- [x] Recurrent MADDPG / MATD3 / MASAC (`RecReplayBufferMA`; `target_actions(batch)` starts from each agent's stored hidden state)
- [ ] Other agents' actions from their current policies in the MADDPG actor loss (option; now from the buffer)
- [x] Multi-agent check (`check_multi_agent(spec, learners)`)
- [x] Multi-agent runners (`OnPolicyRunnerMA`, `OffPolicyRunnerMA`)
- [ ] Agents leaving mid-episode without `black_death` (an `active` mask in the buffers and losses)
- [ ] Vector envs
- [x] MASAC (and ISAC) on the new stack, relaxed actors for the discrete spaces
- [ ] COMA, QMIX / VDN


## Algorithms:
- [ ] DQN
- [x] A2C
- [x] MA-A2C
- [x] DDPG
- [x] MADDPG
- [x] SAC
    - [ ] D-SAC
    - [ ] SD-SAC
- [x] MA-SAC
- [x] TD3
- [x] MA-TD3
- [x] MBPO
- [x] MA-MBPO
- [x] Dreamer
- [ ] COMA
- [ ] Q-Mix
- [x] PPO
