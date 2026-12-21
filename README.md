# MA-JEPA

A shared local policy learns in a PyTorch world model that predicts each agent’s next observation embedding from the team's histories and actions. Policy exports contain named PyTorch parameters and use a different format from earlier JAX exports.

## Learner

Use Python 3.11 on Linux or macOS. For NVIDIA GPUs use the CUDA build of PyTorch 2.6.0.

```sh
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e '.[dev]'
python -m pytest -q
```

## Simulators

The CPU workers use a separate interpreter so their dependencies stay isolated from PyTorch.
The training examples use A10 with one-step replay weighting, eight workers, EMA targets, shared attention and SIGReg.
For [SMAC](https://github.com/oxwhirl/smac) and [SMACv2](https://github.com/oxwhirl/smacv2), install StarCraft II 4.10.0 and both map packs first. The two upstream Python packages track their default branches.

```sh
uv venv --python 3.11 .venv-smac
uv pip install --python .venv-smac/bin/python -r requirements/smac.txt
export SC2PATH=/path/to/StarCraftII
export MAJEPA_ENV_PYTHON="$PWD/.venv-smac/bin/python"
majepa-train --map 2s3z --seed 0 --steps 105000 --root runs/2s3z-0 \
  --workers 8 --prediction ema --dyn-weight 1.0 --rep-weight 0.1 --replay-weighting one_step
majepa-train --map protoss_5_vs_5 --seed 0 --steps 405000 --root runs/protoss-0 \
  --workers 8 --prediction ema --dyn-weight 1.0 --rep-weight 0.1 --replay-weighting one_step
```

For [Melting Pot](https://github.com/google-deepmind/meltingpot) use `coop_mining` or `commons_harvest__open`.

```sh
uv venv --python 3.11 .venv-mp
uv pip install --python .venv-mp/bin/python -r requirements/meltingpot.txt
export MAJEPA_ENV_PYTHON="$PWD/.venv-mp/bin/python"
majepa-train --map coop_mining --seed 0 --steps 405000 --root runs/mining-0 \
  --workers 8 --prediction ema --dyn-weight 1.0 --rep-weight 0.1 --replay-weighting one_step
majepa-evaluate runs/mining-0/policy.npz --episodes 100
```

Imagined PPO uses two actions per agent sampled without replacement by default.
Set `--imag-action-samples 1` to use a single action. Only the first successor
continues the trajectory. The second uses a one-step target with its own mean
team reward and discounted successor value. Both actions retain team credit
after an individual unit dies. See the [training review](docs/training-review.md)
for the target equations and proposed sampling and replay ablations.

Adam uses epsilon `1e-5` for the world model and `1e-8` for both actor and critic.

For the attention comparison use `--workers 8 --seed 0 --bf16` on 2s3z. Add `--separate-attention` to give reward, termination and availability their own copy of the joint predictor’s attention layers. Both paths receive the same action-conditioned inputs and live-agent mask. The initial weights match, then each copy trains on its own losses. The default shares attention.

## Precision

Training uses BF16 autocast on CUDA GPUs with native support and FP32 otherwise. Select one of `--bf16`, `--fp32` or `--tf32` to override this. The run config and exported policy record the training mode. BF16 covers collection, replay, imagination and each PPO forward pass. Evaluation always uses the FP32 policy for both BF16 and FP32 runs.

The recurrent state, log probabilities, embedding penalties, final reward and value projections, return targets and importance ratios stay in FP32. The learner keeps FP32 parameters and Adam state. Each replay pass reuses recurrent weight casts with FP32 gradient accumulation. Imagined states are stored once in the actor and critic input precision for all PPO epochs.

On CUDA, the first SIGReg backward pass compiles a fused FP32 kernel during warmup. When the compiler is unavailable the learner uses the equivalent PyTorch operations. Both paths use the same projections and reductions.

## Prediction and state consistency

`--prediction hybrid` keeps the original EMA cosine and online Huber losses. Choose `ema` for MSE against the frozen moving average, `detached` for MSE against the current encoder with the target gradient stopped, or `joint` for gradients through both sides. The latter two reuse the online embeddings and skip the EMA network.

`--dyn-weight` and `--rep-weight` scale the prior and posterior gradients of the same KL after a one-nat floor on the sum across factors. Defaults are 1 / factors and 0.1. Equal weights give one jointly differentiated KL. Set both to zero to omit it. `kl_active` measures the fraction of valid active transitions above the floor.

In SMAC, the predicted probability of STOP being available gives the unit's
survival probability. The model learns which other actions are available
conditional on survival. `--deterministic-mask` thresholds
these probabilities at 0.5 during imagination. Replay roots and execution use
the actual legal actions.

`--imagine-from-burn-in` also starts imagined rollouts from valid burn-in rows. With the default four-step burn-in, this gives 67 candidate starts per window instead of 63. Replay losses still exclude the first four rows.

`--two-step` with `--prediction ema` averages the one- and two-step embedding errors. The second prediction uses the state inferred from the first prediction and the next recorded joint action. Both transitions must be valid, with the agent alive at each departure. The KL terms remain one-step.

`--replay-weighting` affects only the real-return value loss. All modes use the same multi-step targets and PPO updates. Select replay samples independently with `--replay-sampling window` (default) or `episode`.

- `cumulative` (A10 default) multiplies joint policy ratios up to the episode or window boundary and caps the product at four.
- `uniform` gives each valid transition weight one, with no correction for older policies.
- `one_step` uses the joint ratio for the current transition only. It caps the ratio at four, then normalizes weights to a mean of one across valid team transitions in the batch. This matches the total weight of `uniform`. Individual normalized weights can exceed four.

## Embedding regularization

`--regularizer` selects a training penalty on live online embeddings, pooled separately per agent after burn-in. The run config and exported policy record the method and weight. Logs include the weighted term `regularization` and the mean within-agent feature standard deviation `embedding_std`.

| Training flags | Weight | Penalty |
|---|---:|---|
| `--regularizer sigreg` | 0.05 | Original [SIGReg](https://arxiv.org/abs/2511.08544) |
| `--regularizer sigreg --reg-weight 0.002` | 0.002 | Reduced SIGReg |
| `--regularizer svreg` | 4.36 | [Sliced variance floor](https://arxiv.org/abs/2611.35007) |
| `--regularizer vcreg` | 0.51 | [VICReg](https://github.com/facebookresearch/vicreg) variance and covariance only, weighted 25 to 1 |
| `--regularizer visreg` | 1.88 | [VISReg](https://github.com/altoslabs/visreg) center, scale and projected quantiles |
| `--regularizer tcsigreg` | 0.09 | [Temporally centered SIGReg](https://arxiv.org/abs/2607.26924) on complete four-step windows within an episode |
| `--regularizer disreg` | 1.0 | [DISReg](https://arxiv.org/abs/2609.23881) adapted to SMAC vectors with a training-only difference encoder and predictor |
| `--regularizer none` | 0 | No explicit embedding penalty |

The original SIGReg, SVReg, VCReg and VISReg weights were calibrated on nine SMACv2 replay batches (three per race, seed 0, 16 sequences × 64 learning rows). The TC-SIGReg and DISReg defaults are starting values. Use `--reg-weight` to match encoder gradient norms on the same batches for a new comparison. DISReg applies this multiplier to the whole penalty, preserving the 0.25, 0.5 and 2 relative weights on static SIGReg, difference prediction and difference SIGReg. SIGReg scales each agent's discrepancy by its live sample count.

## Runs

- `--smoke` runs 16 physical steps, one full-width update on a short sequence and a policy export. Use a fresh output directory per run.
- Standard training counts physical transitions including 5,000 warm-up steps. The runner finishes the current worker batch and logs the actual count. It evaluates 32 episodes every 5,000 steps and 100 at the end. Results are win fractions for SMAC and summed team returns for Melting Pot.
- The runner atomically replaces `policy.npz` before each scheduled evaluation and at the end of training. This inference export records the step count. Check `metrics.jsonl` for `"complete": true` to confirm the run finished. Settings are in `config.json`.
- For optional logging install the `tracking` extra and pass `--wandb-project NAME`. The runner reports a nonzero exit code to W&B if training or evaluation raises an exception.
- The CUDA learner uses fused Adam and captures the full update after three ordinary training updates. Pass `--no-graphs` for eager execution. CPU runs always use eager execution. Check `graph_active` at learner update 5 to verify capture.
- The CLI enforces deterministic PyTorch algorithms with separate simulator, replay, policy, learner and evaluation RNG streams. Keep precision, GPU type, worker count and software fixed. Different devices or versions can produce different trajectories.
- Run `python -m pytest tests/test_device_parity.py` to compare a fixed predictor update against CPU and check six seeded eager and captured updates, including optimizer states, in both FP32 and BF16 where supported.
- Native Melting Pot can vary with the same seed. `--ordered-lua` sorts iteration over avatars, spawn groups and equal-priority updates in a private temporary copy. This simulator variant is recorded in the checkpoint and reused for evaluation. Report its results separately.

## License and attribution

MA-JEPA uses the [MIT license](LICENSE). An earlier PyTorch prototype included code from [DMAWM](https://github.com/DiXue98/DMAWM/tree/2acaaeb82805b55d275e3ce08ac8f713ec9afbb2) (Copyright (c) 2026 Di Xue) under the same MIT terms. The current package has no DMAWM dependency.
