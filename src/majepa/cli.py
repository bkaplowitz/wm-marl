"""Command-line entry points. Set cuBLAS determinism before importing PyTorch."""

import argparse
import json
import os
from pathlib import Path

from .config import PREDICTIONS, REGULARIZERS, REPLAY_WEIGHTINGS, Config
from .envs import TASKS, family
from .replay import SAMPLING


def _runtime():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from . import runner

    return runner


def train(argv=None):
    p = argparse.ArgumentParser(description="Train predictive MA-JEPA")
    p.add_argument("--map", required=True, choices=TASKS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=105000)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--capacity", type=int, default=250000)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument(
        "--imag-action-samples",
        type=int,
        choices=(1, 2),
        default=Config.imag_action_samples,
        help="One or two actions per agent in imagined PPO batches",
    )
    p.add_argument(
        "--replay-sampling",
        choices=SAMPLING,
        default="window",
        help="Draw uniform windows or sample episodes uniformly and pack their segments",
    )
    p.add_argument(
        "--replay-weighting",
        choices=REPLAY_WEIGHTINGS,
        default=Config.replay_weighting,
        help="Replay value loss weights: cumulative ratios, uniform, or normalized one-step ratios",
    )
    p.add_argument(
        "--prediction",
        choices=PREDICTIONS,
        default=Config.prediction,
        help="Original cosine + Huber (hybrid), or MSE against EMA, detached online or joint online embeddings",
    )
    p.add_argument("--dyn-weight", type=float, help="Dynamics KL weight (default: 1 / factors)")
    p.add_argument(
        "--two-step",
        action="store_true",
        help="Average one- and two-step JEPA prediction errors with --prediction ema",
    )
    p.add_argument(
        "--imagine-from-burn-in",
        action="store_true",
        help="Also start imagined rollouts from burn-in rows while keeping replay losses unchanged",
    )
    p.add_argument(
        "--deterministic-mask",
        action="store_true",
        help="Threshold imagined SMAC action availability at 0.5",
    )
    p.add_argument(
        "--rep-weight", type=float, default=Config.rep_weight, help="Representation KL weight"
    )
    p.add_argument(
        "--regularizer",
        choices=REGULARIZERS,
        default="sigreg",
        help="Live embedding penalty (default: sigreg)",
    )
    p.add_argument("--reg-weight", type=float, help="Override the regularizer's weight")
    p.add_argument(
        "--ordered-lua",
        action="store_true",
        help="Melting Pot only. Use stable iteration order in an isolated copy of the simulator scripts.",
    )
    p.add_argument(
        "--world-eps", type=float, default=Config.world_eps, help="World Adam epsilon"
    )
    p.add_argument(
        "--separate-attention",
        action="store_true",
        help="Give reward, termination and availability their own copy of team attention",
    )
    p.add_argument("--no-graphs", action="store_true", help="Use eager updates on CUDA")
    precision = p.add_mutually_exclusive_group()
    precision.add_argument(
        "--bf16", action="store_true", help="Use BF16 autocast (default on supported CUDA GPUs)"
    )
    precision.add_argument("--fp32", action="store_true", help="Use full precision throughout")
    precision.add_argument(
        "--tf32", action="store_true", help="Use TF32 tensor cores on NVIDIA GPUs"
    )
    p.add_argument("--wandb-project", help="Enable optional W&B metric logging")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Collect 16 real steps, run one full-width update and export the policy",
    )
    args = p.parse_args(argv)
    if args.ordered_lua and family(args.map) != "meltingpot":
        p.error("--ordered-lua is specific to Melting Pot")
    if args.regularizer == "disreg" and family(args.map) == "meltingpot":
        p.error("This DISReg adaptation requires vector observations")
    if args.smoke:
        args.workers, args.steps, args.capacity = 1, 16, 32
    if not 0 <= args.seed < 2**32 or min(args.workers, args.eval_every) < 1:
        p.error("Use a uint32 seed and positive worker count and evaluation interval")
    try:
        config = Config(
            prediction=args.prediction,
            imag_action_samples=args.imag_action_samples,
            two_step=args.two_step,
            imagine_from_burn_in=args.imagine_from_burn_in,
            deterministic_mask=args.deterministic_mask,
            replay_weighting=args.replay_weighting,
            dyn_weight=args.dyn_weight,
            rep_weight=args.rep_weight,
            regularizer=args.regularizer,
            reg_weight=args.reg_weight,
            world_eps=args.world_eps,
            separate_attention=args.separate_attention,
        )
    except ValueError as error:
        p.error(str(error))
    needed = args.workers * config.sequence
    if not args.smoke and (args.steps < 5008 or needed > min(args.capacity, 5000)):
        p.error("Need at least 5008 steps and enough replay and prefill for 68 rows per worker")
    if args.root.exists() and (not args.root.is_dir() or any(args.root.iterdir())):
        p.error("Use a new or empty run directory")
    _runtime().train(args, config)


def evaluate(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a saved MA-JEPA policy")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--episodes", type=int, default=100)
    args = p.parse_args(argv)
    if args.episodes < 1:
        p.error("Episodes must be positive")
    result = _runtime().evaluate_file(args.checkpoint, args.episodes)
    print(json.dumps(result, allow_nan=False))
