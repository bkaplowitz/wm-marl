"""Policy export and evaluation without native simulators."""

import numpy as np
import pytest
import torch

from majepa import runner
from majepa.config import Config
from majepa.models.predictive import initialize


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
