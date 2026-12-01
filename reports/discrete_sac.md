# Discrete SAC

## Question

SAC's actor loss is `α log π(a|s) − Q(s, a)` with a reparameterized action
`a`. On Discrete and MultiDiscrete spaces there is no reparameterized hard
action, and the library's critics take the action as an input,
`Q(s, a)`, as DDPG/TD3 and the multi-agent critics (MADDPG, MASAC) do. Which
way of running SAC on discrete actions works, and which entropy term goes
with it?

## Options

| Option | Action fed to the critic | Entropy term (`log π` in the losses) |
|---|---|---|
| A | per-action critic `Q(s, ·)` (one branch per sub-space) | exact expectation over the actions (Christodoulou 2019) |
| B1 | relaxed Gumbel-Softmax sample `y` (stored as sampled) | `y · log_softmax(logits)`: the sample's "log-prob" under the categorical |
| B2 | straight-through: hard one-hot forward, relaxed gradient | exact categorical entropy `−Σ π log π` |
| B3 | relaxed sample `y` | Concrete (Gumbel-Softmax) density of `y` |
| B4 | relaxed sample `y` | exact categorical entropy `−Σ π log π` |
| C | action-input critic evaluated on every (joint) one-hot action | exact expectation, as A |
| D | Box SAC (squashed Gaussian) over scores, the env takes their argmax | Gaussian log-prob |

References: PPO, TD3 with relaxed actions (the library's TD3) and TD3 with a
straight-through actor (hard one-hots stored).

The target entropy of the discrete options is `k × max entropy` (the sum of
`log n` over the sub-spaces). k was swept over 0.98, 0.5 and 0.2 on CartPole
and Acrobot (3 seeds) and the best k per option was kept:
A 0.5, B1 0.2, B2 0.5, B3 0.98, B4 0.2, C 0.2. The common choice 0.98 (from
Christodoulou's discrete SAC) was the best only for B3. Temperature 1 for
the relaxed options; B2 at temperature 0.5 and B3 ran in the sweep only.

## Results

5 seeds (10 for B1 and B4 on Acrobot and LunarLander).

| Env | Option | final | final_stochastic | auc | q_bias | final ±95% | auc ±95% | seeds |
|---|---|---|---|---|---|---|---|---|
| Acrobot-v1 | A | -81.1 | -90.0 | -212.8 | -4.8 | 2.9 | 18.3 | 5 |
| | B1 | -162.1 | -162.2 | -298.5 | -8.6 | 110.4 | 73.1 | 10 |
| | B2 | -333.3 | -354.1 | -399.7 | -14.6 | 200.1 | 119.3 | 5 |
| | B4 | -79.5 | -80.4 | -235.7 | -8.9 | 2.6 | 22.5 | 10 |
| | C | -75.5 | -79.5 | -219.6 | -9.2 | 4.7 | 9.5 | 5 |
| | D | -78.6 | -80.1 | -164.2 | -8.7 | 5.5 | 20.1 | 5 |
| | PPO | -500.0 | -500.0 | -492.8 | 4.7 | 0.0 | 8.8 | 5 |
| | TD3-ST | -471.7 | -448.8 | -478.2 | 5.4 | 55.6 | 8.8 | 5 |
| | TD3-relaxed | -247.3 | -247.6 | -334.8 | -3.2 | 202.2 | 133.4 | 5 |
| CartPole-MultiDiscrete | A | 372.2 | 360.5 | 295.5 | -5.7 | 65.5 | 45.8 | 5 |
| | B1 | 430.8 | 428.1 | 271.0 | -4.7 | 78.1 | 52.0 | 5 |
| | B2 | 217.7 | 161.3 | 194.7 | 3393.7 | 139.7 | 59.6 | 5 |
| | B4 | 413.2 | 406.5 | 260.5 | -2.9 | 85.7 | 11.0 | 5 |
| | C | 486.3 | 489.6 | 329.6 | 2.5 | 26.8 | 14.3 | 5 |
| | D | 210.8 | 207.5 | 188.1 | 83.2 | 106.2 | 42.4 | 5 |
| | PPO | 376.5 | 232.5 | 272.3 | -84.7 | 122.0 | 41.4 | 5 |
| | TD3-ST | 90.4 | 90.0 | 48.5 | -11.8 | 104.0 | 48.9 | 5 |
| | TD3-relaxed | 358.0 | 286.7 | 227.8 | -23.6 | 128.8 | 74.2 | 5 |
| CartPole-v1 | A | 500.0 | 500.0 | 351.3 | -0.5 | 0.0 | 33.3 | 5 |
| | B1 | 479.4 | 480.5 | 323.9 | -10.7 | 29.1 | 18.1 | 5 |
| | B2 | 340.2 | 315.2 | 213.4 | 2293.2 | 117.8 | 60.2 | 5 |
| | B4 | 497.1 | 495.7 | 312.3 | -12.1 | 5.8 | 20.4 | 5 |
| | C | 499.8 | 500.0 | 334.0 | -7.8 | 0.3 | 17.6 | 5 |
| | D | 497.1 | 499.3 | 332.1 | -6.8 | 5.6 | 23.8 | 5 |
| | PPO | 328.2 | 202.7 | 270.8 | -82.3 | 107.7 | 19.0 | 5 |
| | TD3-ST | 18.4 | 18.5 | 27.1 | 0.7 | 18.1 | 35.0 | 5 |
| | TD3-relaxed | 184.6 | 101.9 | 104.7 | -14.0 | 177.1 | 79.0 | 5 |
| LunarLander-v3 | A | 95.9 | 101.8 | 8.7 | -4.4 | 122.4 | 51.8 | 5 |
| | B1 | 147.3 | 146.1 | 13.1 | -12.6 | 66.1 | 30.2 | 10 |
| | B2 | -180.0 | -127.8 | -132.2 | -21.4 | 71.5 | 16.2 | 5 |
| | B4 | 105.9 | 118.1 | 14.0 | -7.3 | 65.3 | 46.4 | 10 |
| | C | 72.4 | 68.3 | 13.6 | -6.3 | 96.8 | 71.1 | 5 |
| | D | 89.2 | 106.3 | -0.2 | 31.5 | 74.7 | 24.1 | 5 |
| | PPO | -424.8 | -7.5 | -1054.5 | 18.8 | 171.5 | 316.5 | 5 |
| | TD3-ST | -302.0 | -232.0 | -256.6 | -7.6 | 135.5 | 62.3 | 5 |
| | TD3-relaxed | 216.1 | 140.1 | 126.4 | -12.2 | 38.3 | 31.5 | 5 |

PPO runs on the same step budgets with untuned settings; it is a sanity
reference, not a tuned baseline.

## Findings

- **Straight-through (B2) overestimates Q badly**: a Q bias of about 2300 on
  CartPole and 3400 on CartPole-MultiDiscrete, and the worst or near-worst
  returns everywhere. The critic only ever sees one-hot vertices in the
  buffer, while the straight-through gradient asks for its slope at the
  relaxed point. The bias comes from the straight-through action, not from
  the entropy term: B4 uses the same exact entropy with relaxed actions and
  has no such bias.
- **B1 and B4 tie on CartPole, CartPole-MultiDiscrete and LunarLander**
  (the gaps are inside the intervals), and **B4 is much more reliable on
  Acrobot**: all 10 B4 seeds end near -80, while several B1 seeds fail
  (-162 ± 110).
- **Exact-expectation options (A, C) are strong on the CartPoles** and good
  on Acrobot, weaker on LunarLander. They need a critic that scores every
  (joint) action: one output per action (A) or one evaluation per joint
  action (C, which grows as the product of the sub-space sizes). Neither fits
  the action-input critics of MultiBinary actions or the multi-agent joint
  critics, so the library keeps the relaxed-action design.
- **D (Box SAC over scores)** solves CartPole and Acrobot but collapses on
  CartPole-MultiDiscrete (211, Q bias 83).
- **TD3-relaxed beats TD3-ST everywhere**, as in the [DDPG study](discrete_ddpg.md).

## Why B4's entropy is exact at any temperature

The relaxed sample is `y = softmax((l + g) / τ)` with Gumbel noise `g`, and
the env executes `argmax(y)`. Dividing by `τ > 0` and the softmax are both
strictly increasing, so `argmax(y) = argmax(l + g)` for every τ: by the
Gumbel-max trick it is an exact sample of `Categorical(π)`. The executed
policy is π at any temperature, and its entropy is exactly `H(π)`, B4's term.
τ changes how soft `y` is, not which action is executed.

What τ does change is the mean of the relaxed sample: `E[y] ≠ π` for τ > 0
(they meet as τ → 0). B1's term `y · log π` has expectation
`Σ E[y]_i log π_i`, so it is unbiased only as τ → 0. With π = [0.7, 0.2, 0.1]
(−H(π) = −0.802), 500k samples:

| τ | argmax frequencies | E[y] | B1's E[y · log π] |
|---|---|---|---|
| 0.1 | [0.70, 0.20, 0.10] | [0.70, 0.20, 0.10] | -0.805 |
| 1.0 | [0.70, 0.20, 0.10] | [0.59, 0.25, 0.15] | -0.973 |
| 5.0 | [0.70, 0.20, 0.10] | [0.41, 0.32, 0.28] | -1.293 |

At τ = 1, B1 reports about 0.17 nats more entropy than this policy has, and
its one-sample estimate is noisy; B4's term and its gradient are exact and
noise-free. Only B4's Q-term keeps the relaxed sample's reparameterized
gradient.

The Concrete density (B3) is the entropy of the continuous `y` on the
simplex, which depends on τ. Spreading `y` within one argmax region raises it
without changing anything the env sees, so it regularizes the wrong
quantity; B3 needed k = 0.98 and did not learn CartPole-MultiDiscrete in the
first single-seed run.

B4 combines B1's relaxed actions with B2's exact entropy. We know of no paper
or implementation that uses exactly this combination.

## In the library

`SAC` and `MASAC` use B4 for the discrete spaces: relaxed actions, stored
and given to the critics, and the exact entropy of the policy as the entropy
term of the actor loss, the soft target and the alpha step (for MultiBinary,
the exact entropy of the Bernoulli distributions, the same argument with the
0.5 threshold: `a > 0.5` is an exact Bernoulli sample at any temperature; it
was not part of the study). Box keeps `-log π(a|s)` of the sample.
`target_entropy_factor=0.2` (`default_target_entropy`), the best k of both B1
and B4. B1 was the library's choice before these 10-seed results.
