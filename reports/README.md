# Reports

Short write-ups of the studies behind some of the library's design choices,
where an algorithm differs from its textbook form or a default was picked
by comparison. Each report gives the question, the options compared, the
results and what the library does as a result.

| Report | Question | Outcome in the library |
|---|---|---|
| [Discrete SAC](discrete_sac.md) | How should SAC act on Discrete / MultiDiscrete spaces with an action-input critic? | Relaxed (Gumbel-Softmax) actions with the exact entropy of the policy (B4) |
| [Discrete DDPG](discrete_ddpg.md) | Relaxed or straight-through actions for DDPG/TD3? Which action in the actor loss? | Relaxed actions stored; `actor_action="mode"` (default) or `"sample"`; `logit_reg` |
| [Dreamer discrete actions](dreamer_discrete_actions.md) | Straight-through, relaxed or REINFORCE actor gradients in imagination? Return normalization? | Inconclusive; relaxed is the library's default (as DDPG/TD3/SAC), straight-through and REINFORCE are options; the library's port reproduces the notebook's results |
| [Exploration noise](exploration_noise.md) | What std should DDPG/TD3's Gaussian noise have, and where is it added? | `NormalNoise(sigma=0.1)` of the half-range for DDPG, TD3, MADDPG, MATD3 |
| [MBPO design](mbpo_design.md) | What does the model see, how do model rollouts end, which holdout metric? | Executed actions for the model, `termination_fn(..., t)`, MSE holdout |

## How to read the tables

The comparisons were run with stand-alone harnesses (plain torch, one small
implementation per option, so the comparison does not depend on the
library's code), except where a row is labelled as the library's agent.

- `final`: mean greedy evaluation return over the last 3 evaluations.
- `final_stochastic`: the same with the stochastic (exploring) policy.
- `auc`: mean greedy evaluation return over all evaluations (area under the
  learning curve, so it rewards learning fast).
- `q_bias`: critic estimate minus the Monte Carlo return at the start states,
  over the last 3 evaluations (positive: overestimation).
- `±` / `ci95`: 1.96 × standard error over seeds.
- `minutes`: wall time per run. Runs were made in several sessions on a
  shared machine, so only compare times within one batch of runs.

Environments: CartPole-v1 (50k steps), Acrobot-v1 (100k), LunarLander-v3
(200k), and CartPole-MultiDiscrete (50k): CartPole with a
`MultiDiscrete([2, 3])` action whose second sub-action is ignored, to check
that an option handles several sub-spaces.

With 5 seeds, differences smaller than the intervals are ties. The reports
say so where it matters.
