"""Synchronous collection, device-resident learning and independent evaluation."""

import json
import time
from dataclasses import asdict, replace
from functools import partial

import numpy as np
import torch

from .config import Config
from .envs import Batch, family
from .models.predictive import act, initial, initialize
from .replay import Replay
from .training.learner import Learner, configure

_LOCAL = ("encoder.", "action.", "latent.", "gru.", "reader.")


def seeds(seed, stream, count):
    return [int(v) for v in np.random.SeedSequence([seed, stream]).generate_state(count)]


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def local(world):
    return {k: v for k, v in world.state_dict().items() if k.startswith(_LOCAL)}


def save(path, c, spec, params, steps):
    world, actor = params
    metadata = dict(config=asdict(c), steps=steps, format="torch-v1", **spec)
    arrays = {k: v.cpu().numpy() for k, v in local(world).items()}
    arrays.update({f"actor.{k}": v.cpu().numpy() for k, v in actor.state_dict().items()})
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(f, meta=json.dumps(metadata), **arrays)
    temp.replace(path)


def evaluate_file(path, episodes):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
        if meta.get("format") != "torch-v1":
            raise ValueError("Expected a PyTorch MA-JEPA policy")
        configure(meta["seed"], tf32=meta.get("tf32", False))
        c = Config(**meta["config"])
        world, actor, _ = initialize(c, meta["obs_shape"], meta["actions"], meta["seed"])
        world.load_state_dict(
            {k: torch.from_numpy(archive[k]) for k in local(world)}, strict=False
        )
        actor.load_state_dict(
            {k: torch.from_numpy(archive[f"actor.{k}"]) for k in actor.state_dict()}
        )
    return evaluate(
        c,
        meta["map"],
        (world.to(device()), actor.to(device())),
        episodes,
        ordered_lua=meta["ordered_lua"],
    )


def _carry(c, envs, workers, dev):
    shape = (workers, envs.n_agents)
    return initial(c, shape, dev), torch.zeros(*shape, envs.n_actions, device=dev)


def _step(policy, params, carry, rows, generator):
    obs, legal, first = (
        torch.from_numpy(np.stack([r[k] for r in rows])).to(generator.device, non_blocking=True)
        for k in ("obs", "avail_actions", "is_first")
    )
    carry, action, logp = policy(*params, carry, obs, legal, first, generator)
    reset = np.array([r["terminated"][0] or r["truncated"][0] for r in rows], bool)
    return carry, action.int().cpu().numpy(), logp.cpu().numpy(), reset


@torch.no_grad()
def evaluate(c, task, params, episodes, policy=None, *, ordered_lua=False):
    # Fixed evaluation scenarios and posterior draws, independent of training seed.
    workers = min(4, episodes)
    quota = np.full(workers, episodes // workers)
    quota[: episodes % workers] += 1
    score = np.zeros(workers)
    wins = 0
    returns = np.zeros(workers)
    policy = policy or partial(act, c, evaluation=True)
    dev = next(params[1].parameters()).device if params else torch.device("cpu")
    generator = torch.Generator(device=dev).manual_seed(seeds(0, 21, 1)[0])
    with Batch(task, seeds(0, 20, workers), ordered_lua=ordered_lua) as envs:
        rows = envs.reset()
        carry = _carry(c, envs, workers, dev)
        while quota.any():
            carry, action, _, reset = _step(policy, params, carry, rows, generator)
            rows = envs.step(action, reset)
            for i, row in enumerate(rows):
                if not quota[i]:
                    continue
                score[i] += row["rewards"].sum()
                if row["terminated"][0] or row["truncated"][0]:
                    wins += row.get("log_battle_won", False)
                    returns[i] += score[i]
                    quota[i] -= 1
                    score[i] = 0
    metric = (
        {"team_return": float(returns.sum() / episodes)}
        if family(task) == "meltingpot"
        else {"win_rate": float(wins / episodes)}
    )
    return dict(episodes=episodes, **metric)


def train(args, c, *, probe=None):
    if args.smoke:
        c = replace(c, batch_size=1, length=5, burn=2)
    workers, seed, root = args.workers, args.seed, args.root
    prefill = 8 if args.smoke else 5000
    configure(seed, tf32=args.tf32)
    dev = device()
    bf16 = args.bf16 or (
        not (args.fp32 or args.tf32)
        and dev.type == "cuda"
        and torch.cuda.is_bf16_supported(including_emulation=False)
    )
    policy = partial(act, c)
    sampling = getattr(args, "replay_sampling", "window")
    replay = Replay(args.capacity, workers, seeds(seed, 10, 1)[0], sampling=sampling)
    generator = torch.Generator(device=dev).manual_seed(seeds(seed, 11, 1)[0])
    worker_seeds = seeds(seed, 12, workers)
    run = None
    exit_code = 1
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    eval_time = 0.0
    steps = 0
    next_eval = args.eval_every

    def log(**values):
        elapsed = time.monotonic() - start
        record = dict(
            steps=steps,
            updates=learner.step,
            train_seconds=elapsed - eval_time,
            wall_seconds=elapsed,
            **values,
        )
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with (root / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")
        if run:
            run.log(record)

    def report(episodes):
        nonlocal eval_time
        before = time.monotonic()
        result = evaluate(c, args.map, params, episodes, ordered_lua=args.ordered_lua)
        eval_time += time.monotonic() - before
        log(**result)

    try:
        with Batch(args.map, worker_seeds, ordered_lua=args.ordered_lua) as envs:
            spec = dict(
                map=args.map,
                ordered_lua=args.ordered_lua,
                seed=seed,
                tf32=args.tf32,
                bf16=bf16,
                obs_shape=envs.obs_shape,
                actions=envs.n_actions,
                agents=envs.n_agents,
            )
            learner = Learner(
                c,
                envs.obs_shape,
                envs.n_actions,
                seed,
                dev,
                graphs=not args.no_graphs,
                bf16=bf16,
            )
            params = learner.world, learner.actor
            config = dict(
                **spec,
                model=asdict(c),
                family=family(args.map),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                numpy=np.__version__,
                device=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                deterministic=torch.are_deterministic_algorithms_enabled(),
                cuda_graphs=learner.graphs,
                workers=workers,
                worker_seeds=worker_seeds,
                capacity=args.capacity,
                replay_sampling=sampling,
                steps=args.steps,
                prefill=prefill,
                eval_every=args.eval_every,
            )
            (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            if args.wandb_project:
                import wandb

                run = wandb.init(project=args.wandb_project, config=config, dir=str(root))
                run.define_metric("*", step_metric="steps")
            rows = envs.reset()
            for row in rows:
                row.update(
                    action=np.zeros(envs.n_agents, np.int32),
                    logp=np.zeros(envs.n_agents, np.float32),
                )
            replay.add(rows)
            carry = _carry(c, envs, workers, dev)
            while steps < args.steps:
                with learner.autocast():
                    carry, action, logp, reset = _step(policy, params, carry, rows, generator)
                rows = envs.step(action, reset)
                for i, row in enumerate(rows):
                    row.update(
                        action=np.zeros_like(action[i]) if reset[i] else action[i],
                        logp=np.zeros_like(logp[i]) if reset[i] else logp[i],
                    )
                replay.add(rows)
                steps += workers - int(reset.sum())
                # Count physical transitions only. Never tune replay ratio to wall time.
                while learner.step < (steps - prefill) // 8:
                    batch = {
                        k: torch.from_numpy(v).to(dev, non_blocking=True)
                        for k, v in replay.sample(c.batch_size, c.sequence).items()
                    }
                    metrics = learner.update(batch)
                    if probe is not None and learner.step % 500 == 0:
                        log(**probe(learner, batch, replay.last_starts))
                    if learner.step in (1, 5) or learner.step % 100 == 0:
                        vals = torch.stack(list(metrics.values())).tolist()
                        log(graph_active=learner.graph is not None, **dict(zip(metrics, vals)))
                if not args.smoke and steps >= next_eval and steps < args.steps:
                    save(root / "policy.npz", c, spec, params, steps)
                    report(32)
                    next_eval = (steps // args.eval_every + 1) * args.eval_every
            save(root / "policy.npz", c, spec, params, steps)
        if not args.smoke:
            report(100)
        log(complete=True)
        exit_code = 0
    finally:
        if run is not None:
            run.finish(exit_code=exit_code)
