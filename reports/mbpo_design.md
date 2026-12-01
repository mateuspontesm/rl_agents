# MBPO design notes

MBPO ([Janner et al. 2019](https://arxiv.org/abs/1906.08253)) fits an
ensemble of probabilistic dynamics models on the real transitions, branches
short rollouts of the agent's policy from real states, and trains an
off-policy agent on a mix of real and model transitions. The library's
`MBPO(spec, agent, ...)` follows the paper's defaults (an ensemble of 7 with
5 elites, 100k branches per rollout, 5% real data). This report explains
where it differs from the paper's SAC-only, continuous-action setting.

## Any off-policy agent

MBPO only needs two things from the agent: actions for the rollouts and an
update on a batch. The library uses `agent.act_tensor(obs, explore=True)`
and `agent.update(batch)`, so SAC (as in the paper), TD3 and DDPG all work.
The rollouts use the agent's own exploration: SAC samples its policy, and
DDPG/TD3 add their exploration noise in `act_tensor`, with a draw per branch
(see [Exploration noise](exploration_noise.md)). On-policy agents would need
the branches written into an on-policy buffer and truncated, a possible later
option.

## What the model sees: the executed action

The agents store their own action format: relaxed one-hot samples for
discrete spaces (see [Discrete DDPG](discrete_ddpg.md)), the unclipped values
for Box. The env executes `action_to_env(action)`: the argmax of each
discrete part, a 0.5 threshold for MultiBinary, a clip for Box. The model is
fit on, and rolled out with, this **executed** action (`executed_action`):

- The env's transition depends only on the executed action, so a model of
  `P(s' | s, executed action)` is the right model.
- The model buffer stores `(s, ã, r̂, ŝ')` with the agent's own action `ã`,
  as the real buffer stores `(s, ã, r, s')`: model and real transitions have
  the same form, and the critic learns `Q(s, ã)` the same way from both.
- The model is fit on one-hot / 0-1 / in-bounds inputs only. A relaxed
  action inside the simplex (e.g. `[0.2, 0.7, 0.1]`) would be an input the
  model never saw; the executed action keeps its inputs in distribution.

`executed_action` is the default conversion (`action_to_env`) on tensors.
An actor with its own `transform_action_for_env` (another action encoding)
would make the env execute something other than what the model is fit on,
so MBPO raises for it.

This does not change the policy's training: MBPO never backpropagates
through the model (the model only generates data), so the argmax and the
clip never enter a gradient. The ST / relaxed / REINFORCE question of
[Dreamer](dreamer_discrete_actions.md), whose actor learns through the
model, does not arise.

## How model branches end

- `termination_fn(obs, action, next_obs, t)` returns the terminated branches
  (numpy arrays). It gets `t`, the step's index in its episode, so tasks with
  a fixed horizon (an env that always ends after 500 steps, say) can end
  their branches; without `t` such a termination cannot be written.
- `max_episode_steps` truncates branches as the env's time limit does: they
  end but keep the bootstrap (done without terminal), since a time limit is
  not part of the task's dynamics.
- Without `termination_fn`, a learned done head (a binary output of the
  ensemble) decides, with probability > 0.5.

The episode step comes from the replay buffer: `push(..., t=t)` stores it
(an optional column, required on every push once given), sampled as
`batch.t`.

## Holdout metric: MSE, and why the variance is still learned

`fit_dynamics` (`model_based/mbpo.py`, the training of `DynamicsEnsemble`) early-stops each model on a holdout set and restores
its best weights. With MBPO's holdout metric, the MSE of the mean, "best"
is the epoch where the mean stopped improving, which comes before the
variance heads are trained. A single long fit therefore keeps weights whose
variances are barely trained: on data with two noise levels (std 0.5 and
0.05, a 100-fold variance ratio), a single fit with the MSE metric did not
even reach a 4-fold ratio between the two regions (the first version of the
test failed this way).

MBPO does not fit once: it refits the warm-started model every few hundred
env steps, and each fit keeps improving the variance. In the same test, 60
short fits (10 epochs each, as MBPO's repeated fits) learned variances
following the noise (more than 4 times larger in the noisy region). The
default stays MSE, as the paper; `holdout_metric="nll"` (the Gaussian
negative log-likelihood) learns the variance in a single fit, for uses that
fit the model once.
