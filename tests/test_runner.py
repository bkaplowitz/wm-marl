"""Policy export and evaluation without native simulators."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from majepa import runner
from majepa.config import Config
from majepa.models.predictive import initialize


@pytest.mark.parametrize("fail", [False, True])
def test_policy_export_and_run_status_at_evaluation(tmp_path, monkeypatch, fail):
    workers = 50
    row = dict(
        obs=np.ones((1, 2), np.float32),
        avail_actions=np.array([[False, True, True]]),
        agent_mask=np.array([[True]]),
        rewards=np.ones((1, 1), np.float32),
        terminated=np.array([False]),
        truncated=np.array([False]),
    )
    game = SimpleNamespace(
        n_agents=1,
        n_actions=3,
        obs_shape=(2,),
        reset=lambda: [dict(row, is_first=np.array([True])) for _ in range(workers)],
        step=lambda *_: [dict(row, is_first=np.array([False])) for _ in range(workers)],
    )
    monkeypatch.setattr(runner, "Batch", lambda *a, **kw: nullcontext(game))
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    evaluate = Mock(return_value={})
    monkeypatch.setattr(runner, "evaluate", evaluate)
    c = Config(
        hidden=8,
        embed=8,
        width=8,
        factors=2,
        classes=2,
        heads=2,
        depth=1,
        batch_size=1,
        burn=0,
        length=4,
        horizon=1,
        epochs=1,
    )
    args = SimpleNamespace(
        root=tmp_path,
        map="3m",
        seed=7,
        steps=5100,
        workers=workers,
        eval_every=5050,
        capacity=workers * c.sequence,
        smoke=False,
        tf32=False,
        fp32=True,
        bf16=False,
        no_graphs=True,
        ordered_lua=False,
        wandb_project="test",
    )
    if fail:
        evaluate.side_effect = RuntimeError("disconnect")
        with pytest.raises(RuntimeError, match="disconnect"):
            runner.train(args, c)
    else:
        runner.train(args, c)
    with np.load(tmp_path / "policy.npz") as archive:
        saved_steps = json.loads(str(archive["meta"]))["steps"]
    assert saved_steps == (args.eval_every if fail else args.steps)
    wandb.init.return_value.finish.assert_called_once_with(exit_code=int(fail))


def test_saved_policy_preserves_local_parameters_and_environment_mode(tmp_path, monkeypatch):
    c = Config(
        hidden=8,
        embed=16,
        width=8,
        classes=2,
        factors=2,
        depth=1,
        heads=2,
        regularizer="svreg",
        reg_weight=0.3,
    )
    world, actor, _ = initialize(c, (44, 44, 3), 8, seed=4)
    path = tmp_path / "policy.npz"
    spec = dict(
        map="coop_mining", seed=4, agents=4, obs_shape=(44, 44, 3), actions=8, ordered_lua=True
    )
    runner.save(path, c, spec, (world, actor), steps=40)

    def check(config, task, params, episodes, *, ordered_lua):
        assert ordered_lua and config == c and task == "coop_mining" and episodes == 32
        for actual, want in zip(
            (runner.local(params[0]), params[1].state_dict()),
            (runner.local(world), actor.state_dict()),
        ):
            assert actual.keys() == want.keys()
            for k in want:
                torch.testing.assert_close(actual[k].cpu(), want[k], atol=0, rtol=0)
        return 32

    monkeypatch.setattr(runner, "evaluate", check)
    assert runner.evaluate_file(path, 32) == 32


@pytest.mark.parametrize("episodes", [32, 100])
def test_distinct_worker_episode_lengths_get_equal_weight(monkeypatch, episodes):
    class Games:
        n_agents = 1
        n_actions = 2

        def __init__(self, task, seeds, *, ordered_lua):
            self.t = np.zeros(len(seeds), int)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def reset(self):
            return self.step(None, np.ones_like(self.t, bool))

        def step(self, actions, reset):
            self.t = np.where(reset, 0, self.t + 1)
            return [
                dict(
                    obs=[[t]],
                    avail_actions=[[False, True]],
                    is_first=[t == 0],
                    terminated=[t == i + 1],
                    truncated=[False],
                    rewards=np.array([[1.0]]),
                    log_battle_won=(i == 0),
                )
                for i, t in enumerate(self.t)
            ]

    def policy(carry, obs, legal, first, key):
        return carry, torch.ones(obs.shape[:2], dtype=torch.int32), torch.zeros(obs.shape[:2])

    monkeypatch.setattr(runner, "Batch", Games)
    result = runner.evaluate(Config(), "2s3z", (), episodes, policy)
    assert result == dict(episodes=episodes, win_rate=0.25)
