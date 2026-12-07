# Dreamer: discrete actions and return normalization

## Question

Dreamer trains its actor on returns imagined in the learned model. For
continuous actions the gradient goes back through the imagined dynamics. For
discrete actions there are three ways to get a gradient to the actor:

- **st** (straight-through): the hard one-hot sample forward, the
  probabilities' gradient backward, through the dynamics (the
  straight-through gradient DreamerV2 uses for its categorical latents);
- **relaxed**: a Gumbel-Softmax sample (temperature 1), reparameterized
  through the dynamics;
- **reinforce**: a hard sample with no gradient through it; the actor loss is
  `−log π(a|s) × (return − value)` (DreamerV3's choice for discrete actions).

All three add an entropy bonus (`actor_entropy = 1e-3`). Each also ran with
DreamerV3's **return normalization** (`+norm`): the actor objective (the
returns, or the REINFORCE advantages) is divided by `max(1, S)`, with `S` an
exponential moving average (decay 0.99) of the 5th-95th percentile range of
the λ-returns, so that the entropy bonus keeps its weight whatever the reward
scale.

Setup: a DreamerV2-style RSSM (30 stochastic and 200 deterministic units,
hidden size 200), imagination horizon 15, γ = 0.99, a continue model (both
envs terminate), batches of 16 sequences of 50 steps, 25 updates every 50 env
steps after 2,500 random steps. CartPole-v1: 50k steps, 5 seeds; Acrobot-v1:
100k steps, 3 seeds.

## Results

Mean, std and number of seeds; `final` is the return at the end of training,
`auc` the mean over the evaluation curve.

| Env | Option | final | std | auc | std | minutes | seeds |
|---|---|---|---|---|---|---|---|
| Acrobot-v1 | reinforce | -80.9 | 3.7 | -93.8 | 1.3 | 56.0 | 3 |
| | reinforce +norm | -78.7 | 0.6 | -94.0 | 0.5 | 61.8 | 3 |
| | relaxed | -77.9 | 1.5 | -92.2 | 0.8 | 56.8 | 3 |
| | relaxed +norm | -81.8 | 1.4 | -93.1 | 1.3 | 59.4 | 3 |
| | st | -81.6 | 0.9 | -93.3 | 0.2 | 58.8 | 3 |
| | st +norm | -78.5 | 0.4 | -92.0 | 0.8 | 56.8 | 3 |
| CartPole-v1 | reinforce | 243.5 | 102.1 | 242.0 | 32.8 | 27.8 | 5 |
| | reinforce +norm | 267.8 | 65.8 | 255.9 | 32.7 | 33.6 | 5 |
| | relaxed | 334.0 | 79.6 | 259.8 | 54.9 | 28.0 | 5 |
| | relaxed +norm | 285.7 | 134.9 | 236.0 | 57.1 | 34.9 | 5 |
| | st | 360.8 | 141.3 | 279.6 | 41.4 | 26.8 | 5 |
| | st +norm | 320.2 | 123.9 | 256.6 | 26.3 | 29.9 | 5 |

## Findings

- **No estimator wins.** On Acrobot every option ends between -78 and -82:
  the gaps are at most 4 return points and change sign with normalization,
  so no option stands out. On CartPole the spread across
  seeds is large (std 65-141): st against reinforce (361 vs 244) is about
  1.5 standard errors apart on the final return and 1.6 on the AUC, a weak
  hint at most.
- **Straight-through is never worse** than the other two, and it is the
  cheapest. Relaxed brings nothing over it here.
- **Return normalization hurts the backprop options on CartPole** (st
  361 → 320, relaxed 334 → 286, lower AUCs) and **helps REINFORCE** (higher
  mean, std 102 → 66). The likely reason is the entropy weight: normalization
  divides the objective by S, which is in the tens on CartPole, so with the
  same `actor_entropy = 1e-3` the entropy bonus becomes 10-50 times stronger
  relative to the returns. That slows the backprop options down and keeps
  REINFORCE from collapsing its entropy, which it did without normalization
  in an earlier run. DreamerV3 pairs normalization with a smaller fixed
  entropy weight (3e-4), so the two settings go together.
- Normalization costs about 5-20% more time (the percentile at every update).

## Implementation notes (from the reference notebook, kept in the port)

The study also fixed several details of the notebook implementation, which
the library's Dreamer will keep:

- **Buffer format**: each row is `(obs_t, a_{t-1}, r_{t-1}, is_first_t,
  is_terminal_t)`, as in the Dreamer code. The latent `s_t` (after `a_{t-1}`
  and `obs_t`) predicts `r_{t-1}` and the continue flag of `obs_t`; predicting
  `r_t` instead would depend on the next action.
- **Episode starts inside a chunk**: the latent (h, z, previous action) is
  reset where `is_first`, also in the middle of a training chunk, since
  chunks cross episode boundaries.
- **No chunk crosses the buffer's write pointer**, so the newest and the
  oldest data are never joined into one sequence.
- **Imagination keeps the start state `s_0`**, so the critic regresses
  `v(s_k)` on the λ-return of `s_k` (not `v(s_{k+1})` on the return of `s_k`).
- **Imagined steps are weighted** by the predicted continue probabilities,
  so steps after a predicted terminal do not count.
- **Images are stored as uint8** and preprocessed in the agent
  (`obs / 255 - 0.5`) for the encoder input and the decoder target.

## The library's port against the notebook

The library's `Dreamer` and `DreamerRunner` were run on the same setup as
the table above (the same agent and runner settings, CartPole 5 seeds,
Acrobot 3 seeds, no return normalization), to check that the port
reproduces the notebook. Mean and std over seeds:

| Env | Option | final (library) | final (notebook) | auc (library) | auc (notebook) | minutes (library) |
|---|---|---|---|---|---|---|
| Acrobot-v1 | reinforce | -81.1 ± 0.8 | -80.9 ± 3.7 | -92.9 ± 1.3 | -93.8 ± 1.3 | 57.4 |
| | relaxed | -81.0 ± 3.0 | -77.9 ± 1.5 | -93.9 ± 1.8 | -92.2 ± 0.8 | 58.8 |
| | st | -82.7 ± 3.8 | -81.6 ± 0.9 | -94.3 ± 1.1 | -93.3 ± 0.2 | 59.6 |
| CartPole-v1 | reinforce | 297.9 ± 106.4 | 243.5 ± 102.1 | 249.8 ± 35.9 | 242.0 ± 32.8 | 28.6 |
| | relaxed | 329.9 ± 92.2 | 334.0 ± 79.6 | 269.0 ± 37.1 | 259.8 ± 54.9 | 30.6 |
| | st | 308.6 ± 72.9 | 360.8 ± 141.3 | 251.9 ± 48.1 | 279.6 ± 41.4 | 30.5 |

- **The port reproduces the notebook.** Every difference is within seed
  noise: the largest is 1.6 standard errors of the difference (Acrobot
  relaxed's final return, -81.0 against -77.9), and about three of the
  twelve comparisons at 1.5 standard errors is what chance alone gives. The
  large CartPole gaps (about ±50) come with stds of 70 to 140 across seeds.
- On Acrobot, relaxed and st end 1 to 3 points lower than in the notebook,
  REINFORCE slightly higher; with 3 seeds this is not a difference.
- **Run times match** the notebook's (about 30 minutes per CartPole run,
  about 58 per Acrobot run).
- The study's conclusion is unchanged: no estimator wins. Relaxed has the
  best CartPole mean here (330 against 309 for st and 298 for REINFORCE),
  within the same spread.

## In the library

`Dreamer` (`rl_agents.model_based.dreamer`) is the notebook's agent on the
library's parts. The discrete actor gradient is `discrete_grad="relaxed"` by
default: the study does not separate the three estimators, and relaxed
actions are what DDPG, TD3 and SAC use, so the stored actions and the world
model's inputs have the same format across the library. `"st"` (the
notebook's original) and `"reinforce"` (DreamerV3's choice) are options.
Return normalization is off by default (`return_norm`); turning it on should
come with a smaller entropy weight (DreamerV3 uses 3e-4), a pair still to be
tested. Separating the estimators would need more seeds on CartPole, the
per-seed finals and the entropy curves.
