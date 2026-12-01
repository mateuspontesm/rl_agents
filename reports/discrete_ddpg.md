# Discrete DDPG

## Questions

1. DDPG needs a reparameterized action for its actor loss `−Q(s, μ(s))`. On
   Discrete and MultiDiscrete spaces, should the actor output relaxed
   Gumbel-Softmax actions (as the original MADDPG code) or straight-through
   hard one-hots (STGS, as in "Revisiting the Gumbel-Softmax in MADDPG",
   [uoe-agents/revisiting-maddpg](https://github.com/uoe-agents/revisiting-maddpg))?
2. Should the target action of the TD target be the target policy's mode
   (deterministic) or a sample (stochastic)?
3. Which parts of the MADDPG recipe matter: the action used in the actor
   loss, MADDPG's regulariser on the logits, the actor's gradient clip?

## Options

One small DDPG (plain torch: an actor giving logits, a critic `Q(s, a)` with
the action as input, target copies, soft updates, one update per env step),
with the options differing only in the action the critic sees:

- **relaxed**: Gumbel-Softmax at temperature 1. The relaxed sample is stored
  and given to the critic; the actor loss uses a relaxed sample (as MADDPG's
  code).
- **ST**: straight-through Gumbel-Softmax at temperature 1 (their STGS-1):
  the forward action is the hard one-hot `argmax(logits + g)` (stored and
  given to the critic), the gradient is the relaxed sample's.

Target actions, for both: **deterministic** (the target policy's
probabilities for relaxed, the one-hot of its most likely action for ST) or
**stochastic** (a relaxed sample, or a hard Gumbel-max sample for ST, as in
the revisiting-maddpg code). Both use `logit_reg = 1e-3 × mean(logits²)` in
the actor loss and a gradient clip of 1.0, as both reference codes.

Reference: **DDPG-lib**, the library's DDPG at the time (relaxed actions
stored; the actor's probabilities in the actor loss and as target actions;
no logit regulariser; actor gradient clip 0.5).

## Results: relaxed vs straight-through

5 seeds. `entropy` is the policy's mean entropy at the end.

| Env | Option | final | final_stochastic | auc | q_bias | entropy | final ±95% | auc ±95% |
|---|---|---|---|---|---|---|---|---|
| Acrobot-v1 | DDPG-lib | -70.5 | -75.1 | -104.9 | 1.3 | | 6.5 | 4.6 |
| | ST, deterministic target | -92.9 | -104.4 | -159.1 | 2.6 | 0.61 | 12.6 | 46.1 |
| | ST, stochastic target | -108.8 | -130.9 | -215.1 | -9.2 | 0.72 | 39.3 | 58.9 |
| | relaxed, deterministic target | -72.2 | -71.6 | -111.9 | 1.2 | 0.11 | 6.5 | 14.1 |
| | relaxed, stochastic target | -71.5 | -73.5 | -102.0 | 0.7 | 0.11 | 1.7 | 5.1 |
| CartPole-MultiDiscrete | DDPG-lib | 255.0 | 181.8 | 204.9 | 73.0 | | 151.4 | 42.3 |
| | ST, deterministic target | 263.1 | 170.7 | 220.2 | 5.6 | 0.56 | 126.6 | 28.1 |
| | ST, stochastic target | 265.1 | 219.4 | 168.9 | 1.2 | 0.24 | 127.9 | 63.6 |
| | relaxed, deterministic target | 268.8 | 255.6 | 225.3 | 52.8 | 0.36 | 120.1 | 25.7 |
| | relaxed, stochastic target | 364.4 | 360.5 | 251.6 | 25.8 | 0.48 | 105.8 | 44.0 |
| CartPole-v1 | DDPG-lib | 230.8 | 184.3 | 153.6 | 28.3 | | 155.3 | 77.9 |
| | ST, deterministic target | 97.0 | 69.2 | 118.9 | 10.5 | 0.31 | 96.8 | 66.6 |
| | ST, stochastic target | 246.4 | 133.9 | 215.8 | -3.2 | 0.37 | 138.2 | 91.1 |
| | relaxed, deterministic target | 421.4 | 419.8 | 255.9 | 4.9 | 0.16 | 76.1 | 31.1 |
| | relaxed, stochastic target | 411.7 | 422.3 | 259.1 | 3.6 | 0.16 | 97.2 | 56.1 |
| LunarLander-v3 | DDPG-lib | 106.0 | 86.2 | 49.3 | 73.7 | | 124.9 | 78.8 |
| | ST, deterministic target | -361.7 | -150.5 | -224.3 | 62.5 | 0.92 | 258.1 | 104.4 |
| | ST, stochastic target | -360.9 | -200.5 | -239.8 | 75.4 | 1.14 | 177.3 | 131.6 |
| | relaxed, deterministic target | 122.1 | 147.1 | 58.2 | 70.4 | 0.23 | 189.7 | 51.5 |
| | relaxed, stochastic target | 81.8 | 77.3 | 81.4 | 100.5 | 0.24 | 157.1 | 38.6 |

- **Relaxed beats straight-through** on CartPole, Acrobot and clearly on
  LunarLander (ST does not learn it); they tie on CartPole-MultiDiscrete.
  The discrete SAC study found the same for TD3 (TD3-relaxed against TD3-ST).
- **Deterministic and stochastic targets make no consistent difference**
  (the sign changes between envs, inside the intervals).

### Why straight-through does worse for a deterministic actor

With ST, the buffer only holds one-hot vertices, so the critic is trained
on the vertices of the simplex only. The actor's gradient, though, is the
critic's slope at the relaxed point inside the simplex, where the critic was
never trained: an extrapolation. Straight-through gradients are only a good
estimate of the gradient of the expected Q when the critic is (close to)
linear in the action, as a per-action Q-vector `Σ a_i Q_i(s)`; an MLP critic
with the action as input is not. With relaxed actions stored, the critic is
trained on the points where the actor asks for its slope.

The library stores the relaxed actions. Storing straight-through hard
one-hots was also measured on TD3 (TD3-ST in the [SAC study](discrete_sac.md))
and was worse everywhere.

## Ablation: what separates the harness's DDPG from the library's

From "relaxed, deterministic target" (actor loss on a relaxed sample,
`logit_reg = 1e-3`, actor clip 1.0), one factor at a time towards DDPG-lib,
and all of them ("lib-like": mode, reg 0, actor clip 0.5):

| Env | Variant | final | final_stochastic | auc | q_bias | entropy | final ±95% | auc ±95% |
|---|---|---|---|---|---|---|---|---|
| Acrobot-v1 | baseline | -72.2 | -71.6 | -111.9 | 1.2 | 0.11 | 6.5 | 14.1 |
| | actor clip 0.5 | -74.7 | -75.2 | -116.1 | 2.0 | 0.12 | 3.9 | 14.0 |
| | actor mode | -73.8 | -77.5 | -108.2 | 3.0 | 0.26 | 4.4 | 9.7 |
| | reg 0 | -75.2 | -75.6 | -116.3 | 1.1 | 0.05 | 2.3 | 14.6 |
| | lib-like | -67.5 | -69.2 | -106.1 | -0.7 | 0.12 | 2.2 | 8.4 |
| | DDPG-lib | -70.5 | -75.1 | -104.9 | 1.3 | | 6.5 | 4.6 |
| CartPole-MultiDiscrete | baseline | 268.8 | 255.6 | 225.3 | 52.8 | 0.36 | 120.1 | 25.7 |
| | actor clip 0.5 | 320.1 | 330.8 | 246.9 | 32.6 | 0.40 | 121.5 | 34.6 |
| | actor mode | 406.9 | 286.5 | 258.2 | 83.8 | 0.84 | 99.4 | 49.4 |
| | reg 0 | 230.3 | 220.8 | 180.5 | 51.4 | 0.24 | 86.5 | 23.8 |
| | lib-like | 253.9 | 237.4 | 186.3 | 70.9 | 0.83 | 52.6 | 31.4 |
| | DDPG-lib | 255.0 | 181.8 | 204.9 | 73.0 | | 151.4 | 42.3 |
| CartPole-v1 | baseline | 421.4 | 419.8 | 255.9 | 4.9 | 0.16 | 76.1 | 31.1 |
| | actor clip 0.5 | 385.5 | 384.5 | 253.9 | 8.8 | 0.16 | 93.3 | 12.4 |
| | actor mode | 313.8 | 138.3 | 222.0 | 72.3 | 0.41 | 154.4 | 69.4 |
| | reg 0 | 401.0 | 398.8 | 212.1 | 2.6 | 0.06 | 192.0 | 105.1 |
| | lib-like | 309.8 | 216.4 | 214.3 | 54.2 | 0.38 | 158.8 | 56.0 |
| | DDPG-lib | 230.8 | 184.3 | 153.6 | 28.3 | | 155.3 | 77.9 |
| LunarLander-v3 | baseline | 122.1 | 147.1 | 58.2 | 70.4 | 0.23 | 189.7 | 51.5 |
| | actor clip 0.5 | 146.3 | 141.1 | 53.2 | 83.1 | 0.23 | 72.4 | 48.4 |
| | actor mode | 161.7 | 123.7 | 66.3 | 78.3 | 0.41 | 67.4 | 31.4 |
| | reg 0 | 158.7 | 143.0 | 82.6 | 101.7 | 0.19 | 102.0 | 54.8 |
| | lib-like | 0.6 | -1.2 | 5.2 | 187.3 | 0.40 | 153.2 | 54.4 |
| | DDPG-lib | 106.0 | 86.2 | 49.3 | 73.7 | | 124.9 | 78.8 |

- **The action in the actor loss matters most.** With the probabilities
  ("mode"), the Q bias is higher (CartPole 72 vs 5, MultiDiscrete 84 vs 53),
  the policy stays softer (entropy about twice as high) and the sampled
  policy is worse than the greedy one (CartPole 138 vs 314). With a relaxed
  sample, greedy and sampled policies match.
- **The logit regulariser** reduces the spread across seeds on CartPole
  (±76 with it, ±192 at reg 0); elsewhere its effect is inside the
  intervals.
- **The actor's gradient clip** (0.5 vs 1.0) has no clear effect.
- **lib-like reproduces DDPG-lib** within the intervals on Acrobot and the
  CartPoles, which checks the harness; LunarLander is the exception (0.6 vs
  106, both with wide intervals).

### Mode or sample: both are DDPG

The two actor losses are the deterministic and the noisy version of the same
algorithm. "mode" evaluates `Q(s, μ(s))` at the actor's probabilities: the
deterministic action of the DDPG paper, with exploration from the noise
added when acting. "sample" evaluates `Q(s, y)` at a relaxed sample: the
action with its exploration noise, whose reparameterized gradient is the
gradient of the noisy policy's expected Q (SVG(0)), as MADDPG's code does.
Neither changes the critic update.

## In the library

- DDPG, TD3, MADDPG and MATD3 store relaxed actions for discrete spaces.
- `actor_action="mode"` (default, the paper's deterministic action) or
  `"sample"` (the relaxed sample: lower Q bias, and greedy ≈ sampled policy
  in this study). Box actions are the same with both.
- `logit_reg=0` by default (off); MADDPG uses `1e-3`. It acts on the actor's
  output layer through `Actor.logits` (the pre-tanh values for Box).
