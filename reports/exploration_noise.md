# Exploration noise for DDPG and TD3

## Questions

1. What std should the Gaussian exploration noise of DDPG/TD3 have?
2. Should it be added to the action, or before the actor's tanh?
3. Where does the noise live, so that model rollouts (MBPO) can use it?
4. When is a stateful noise (Ornstein-Uhlenbeck) restarted?

## Std: relative to the action bounds

The library's `NormalNoise` used to add a standard normal draw (std 1) to
the action, whatever the bounds:

- on a `[-1, 1]` space (most MuJoCo-style tasks and normalized actions) that
  is the whole half-range: even with the policy's action at 0, about 32% of
  the noisy actions fall outside the bounds and are clipped onto them, so
  exploration is close to random bang-bang control and the buffer fills with
  edge actions the greedy policy rarely takes;
- on Pendulum's `[-2, 2]` it is half the half-range, and on a
  `[-100, 100]` space it would be almost no exploration: the effective
  exploration depended on the env's units.

References: the TD3 paper and its code use `N(0, 0.1 · max_action)`, i.e. 10%
of the half-range; SB3's `NormalActionNoise` has no default std (it must be
given); DDPG's OU noise uses σ = 0.2 on `[-1, 1]` tasks.

## Where to add it

`DeterministicHead` gives `tanh(u) · scale + offset`, with
`scale = (high − low) / 2` and `offset = (high + low) / 2`. Two places are
"before the scaling":

- **After the tanh, in the normalized `[-1, 1]` space.** The scaling is
  linear, so `clip(tanh(u) + σε, −1, 1) · scale + offset` equals
  `clip(a + σ · scale · ε, low, high)` with `a` the scaled action: noise in
  the normalized space is noise on the action with std `σ` times the
  half-range, per dimension, for any bounds (asymmetric ones included). This
  is what TD3's reference code does (`max_action · tanh(...)`, then
  `N(0, max_action · 0.1)` and a clip to `±max_action`).
- **Before the tanh (on `u`).** `tanh(u + σε)` stays inside the bounds
  without clipping, but its effect is scaled by `1 − tanh²(u)`: when the
  actor saturates near a bound, the noise does almost nothing, and
  exploration vanishes where DDPG tends to get stuck. Noise in action space
  still pushes a saturated actor back inside. It also needs code in the head
  (recovering `u` from the action with `atanh` is unstable near the bounds),
  and neither paper does it.

## Pendulum check

With the new default (std 0.2 on Pendulum), `tests/test_runners.py --learn`,
15k steps, 1 seed, mean return of the last 10 training episodes
(Pendulum is solved at about -150 to -200):

| Agent | Last 10 episodes |
|---|---|
| DDPG | -185.7 |
| TD3 | -148.2 |
| SAC (no noise, for reference) | -143.5 |

A sanity check that learning still works (the threshold is -600), not a
tuning study: 0.1 is TD3's published value.

## Where the noise lives

`BaseAgent.act` formats the observations, calls `act_tensor` and converts the
actions to numpy. `act_tensor` takes batched tensors on the device and
returns tensor actions; DDPG and TD3 add their noise there, so MBPO's model
rollouts (`agent.act_tensor(obs, explore=True)`) explore exactly as the agent
does in the env. The noises work on action tensors with a draw per row, so
each env of a vector env (and each model branch) gets its own noise; before,
every env of a vector env got the same noise vector.

## Restarting OU noise

`OUNoise` keeps one process per row. `agent.reset_noise()` restarts them, or
`agent.reset_noise(rows)` only those of the envs whose episode ended; the
runners call it at the start of each training episode. It is separate from
`agent.reset()` (the hidden states), because evaluation episodes call
`reset()` in the middle of a training episode and must not restart the
training noise. A functional noise state (returned by `act` and passed back,
as the hidden states) was considered and not taken: a third return value
would change every `act` call; packing it into the hidden state would make
the recurrent buffers store it as network memory; and it would only matter
for OU, since the default Gaussian noise has no state. MBPO raises with
`OUNoise`: the real episode's OU state is not stored in the buffer, so a
model branch has no state to start from.

## In the library

DDPG, TD3, MADDPG and MATD3 default to `NormalNoise(action_space, sigma=0.1)`
(std `sigma` × each dimension's half-range; a scalar or one value per
dimension). `OUNoise` stays an option (`max_sigma` / `min_sigma` in the
action's units).
