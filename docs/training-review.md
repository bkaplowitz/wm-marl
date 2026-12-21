# MA-JEPA training review

The review of `ma-jepa-icml` at `d96d653` identified six issues. The learner now
uses a consistent team objective for both imagined actions (1) and conditions
SMAC action availability on survival (3). The runner saves policies during
training and reports failures to W&B (4). Sampling (2), replay weighting (5)
and recurrent history (6) retain their original defaults.

## 1. Both actions estimate the same team return

[Imagined PPO](../src/majepa/training/imagination.py) simulates two joint actions
from the same state. Only the first advances the trajectory and gets a multistep
GAE target. The second gets a one-step bootstrap from its own successor.
For agent $i$, let $d$ denote predicted team termination and $\bar r$ the mean
predicted reward across the fixed roster. Primes denote the second branch.

$$
G_{t,i} = \bar r_t + \gamma (1-d_t)
\left[(1-\lambda)V_{t+1,i} + \lambda G_{t+1,i}\right],
\qquad
G'_{t,i} = \bar r'_t + \gamma (1-d'_t) V'_{t+1,i}.
$$

The original second target omitted the discount, used each agent's reward
and cut off its bootstrap at death. A unit can sacrifice itself to secure a
later win. Its last decision should receive credit for that win. The critic
sees which units survived, and dead units make no further decisions. When
the whole team dies, both branches keep the final reward and set $d=1$.
These are the [fixed-roster rules in Appendix D.6 and D.7](https://arxiv.org/pdf/2609.33563#page=17).

At horizon one, identical outcomes and successor values must give identical
targets. For a nonterminal transition with team reward 1, value 10 and
$\gamma=0.99$, both targets are 10.9, including for a unit that just died if
a teammate survived. With a longer horizon, the first action can benefit from
later rewards. In Melting Pot, using the mean gives all agents a cooperative
objective even when their individual rewards differ.

## 2. Sampling a second action without replacement

The default `--imag-action-samples 2` gives each agent a distinct second action
where possible. If its policy is $\pi_i$ and the second draw has marginal
$q_i$, the joint correction is $\prod_i \pi_i(a_i)/q_i(a_i)$ over agents with
a choice. Teammates' actions affect the predicted outcome, so their ratios
matter too. An agent with a single legal action contributes only its first sample.

The extra sample covers more actions but costs another model transition.
The product can concentrate most of the weight on a few draws. With five
agents and two legal actions each at probabilities 0.9 and 0.1, the rare draw
where all five pick their preferred action second has weight $9^5 = 59{,}049$.
This example bounds the weight for that policy. It says little about how
often real batches contain such draws.

**Ablate this first.** Hold replay weighting fixed and compare one action
against the current two. Then test two independent draws with unit weights
to isolate the cost of forcing distinct actions. An optional fourth arm keeps
distinct draws and drops the correction. That changes the objective by
giving extra influence to unlikely actions. Only the first two arms are
currently available through the CLI.

## 3. SMAC action availability given survival

For each valid transition out of a live unit, the [replay loss](../src/majepa/training/world.py)
uses STOP to learn survival. Movement and targeting losses apply only if the
unit survives. The loss denominator still counts all valid live departures.
Dead units retain only NO-OP, and real play uses the simulator's legal mask.

For a move that is always legal while alive, training on deaths as negative
examples teaches a marginal probability of $p$ when survival probability is
$p$. Independently sampling that move and survival then offers it with
probability $p^2$. At 40% survival this gives 16% availability. Conditional
training gives the move a target of one among survivors. The effect on kiting
and win rates still needs measurement.

## 4. Policy exports and failures

The [runner](../src/majepa/runner.py) replaces `policy.npz` atomically before
each scheduled evaluation and at the end of training. An evaluation failure
leaves that policy available. A failure between exports leaves the previous
export, and a failure before the first export can leave no policy. The archive
contains the local inference weights, actor and metadata. Resuming training
would also require learner, optimizer, replay and random state.

Check the archive's `steps` and the `complete` record in `metrics.jsonl` separately.
With tracking enabled, the runner calls W&B with exit code 0 after successful
completion and 1 on an exception. A hard process kill can bypass cleanup.

## 5. Replay weighting

These [weights](../src/majepa/training/losses.py) apply only to the real replay
value loss. The three modes share the same multistep return targets.

| `--replay-weighting` | Benefit | Cost |
|---|---|---|
| `cumulative` (default) | Accounts for joint policy drift through the end of the episode or window. | Products can become very small early in a window. Capping at four limits compensating large weights and can reduce the overall loss scale. |
| `one_step` (README examples) | Corrects the current joint action, caps the ratio at four and normalizes the batch mean to one. | Later actions remain off-policy. Normalized weights can exceed four. |
| `uniform` | Every valid transition contributes equally. | Older policies receive no correction. |

**Test all three** with the same action sampler and replay sampling scheme.
Fresh posterior draws can change action probabilities even with unchanged
parameters. Check this on a fixed policy before interpreting every ratio as
policy drift. V-trace would change the target calculation and merits a separate
experiment if these comparisons show a problem.

For both ablations, pair seeds and maps. Compare returns or win rates at
matched environment steps and again at matched compute. Record time per
update, mean and maximum weight, and effective sample size
$(\sum w)^2 / \sum w^2$ as a fraction of the eligible sample count. Use one
weight per joint draw, excluding forced duplicates, and one per valid team
transition for replay. Break results down by team size and replay position.
Prefer the cheaper or simpler option if the more costly one shows no
reproducible gain across seeds. These are proposed experiments.

## 6. Recurrent replay history

[Replay](../src/majepa/models/predictive.py) starts each window from zero and
uses four burn-in rows by default. Acting carries state from the episode start.
The missing prefix matters only to the extent that it changes useful predictions.
To test this, replay the same observations and actions with full and truncated
history, fixing the parameters and matching posterior randomness on the overlap.
Measure policy KL, value disagreement and prediction error by distance from the
window start before paying for a longer burn-in.
