from types import SimpleNamespace

import numpy as np
import pytest

from majepa.envs import Batch, family, meltingpot, smac


@pytest.mark.parametrize(
    "task, group",
    [
        ("2s3z", "smacv1"),
        ("MMM", "smacv1"),
        ("terran_5_vs_5", "smacv2"),
        ("coop_mining", "meltingpot"),
        ("commons_harvest__open", "meltingpot"),
    ],
)
def test_task_family(task, group):
    assert family(task) == group


@pytest.mark.parametrize(
    "info, terminal",
    [
        ({"episode_limit": True}, False),  # Continuing cap bootstraps.
        ({"battle_won": True}, True),
        ({"battle_won": False}, True),  # Includes finite-horizon caps.
    ],
)
def test_smac_endings_and_dead_agents(monkeypatch, info, terminal):
    native = SimpleNamespace(
        get_env_info=lambda: dict(n_agents=2, n_actions=3, obs_shape=5),
        reset=lambda: None,
        step=lambda actions: (2.5, True, info),
        get_obs=lambda: np.ones((2, 5), np.float32),
        get_avail_actions=lambda: [[0, 1, 1], [1, 0, 0]],
    )
    monkeypatch.setattr(smac, "_make_game", lambda *_: native)
    game = smac.SMAC("2s3z", 7)
    assert game.reset()["is_first"][0]
    row = game.step(np.array([1, 0], np.int32))
    assert row["terminated"][0] == terminal
    assert row["truncated"][0] != terminal
    assert row["log_battle_won"] == info.get("battle_won", False)
    assert row["obs"].dtype == np.float32
    np.testing.assert_array_equal(row["obs"][1], np.zeros(5))
    np.testing.assert_array_equal(row["agent_mask"], [[True], [False]])
    np.testing.assert_array_equal(row["rewards"], [[2.5], [2.5]])
    native.step = lambda actions: (0, True, {})
    with pytest.raises(RuntimeError, match="lost the connection"):
        game.step(np.array([1, 0], np.int32))


def test_smacv2_all_nested_generators_have_independent_repeatable_streams():
    def draw(seed):
        child = SimpleNamespace(rng=np.random.default_rng(), generate=lambda: None)
        parent = SimpleNamespace(rng=np.random.default_rng(), nested=child)
        smac._seed_distributions({"start_positions": parent}, seed)
        return parent.rng.random(), child.rng.random()

    a, b = draw(7)
    assert a != b and (a, b) == draw(7)
    assert (a, b) != draw(8)


def test_meltingpot_local_pooling_rewards_and_time_limit(monkeypatch):
    rgb = np.zeros((88, 88, 3), np.uint8)
    rgb[::2, ::2] = (1, 2, 3)
    ts = SimpleNamespace(
        observation=[{"RGB": rgb}] * 4,
        reward=[3, 1, 0, -1],
        last=lambda: False,
        discount=1,
    )
    game = SimpleNamespace(
        action_spec=lambda: [SimpleNamespace(num_values=8)] * 4,
        reset=lambda: ts,
        step=lambda actions: ts,
    )
    monkeypatch.setattr(meltingpot, "_make_game", lambda *_: game)
    env = meltingpot.MeltingPot("coop_mining", 0)
    assert not env.reset()["rewards"].any()
    env.steps = 999
    row = env.step(np.zeros(4, np.int32))
    assert row["truncated"][0] and not row["terminated"][0]
    assert row["obs"].shape == (4, 44, 44, 3) and row["obs"].dtype == np.uint8
    assert (row["obs"] == [0, 1, 1]).all()
    assert row["rewards"][:, 0].tolist() == ts.reward
    ts.last, ts.discount = lambda: True, 0
    row = env.step(np.zeros(4, np.int32))
    assert row["terminated"][0] and not row["truncated"][0]


def test_batch_orders_workers_resets_selectively_and_propagates_errors(monkeypatch, tmp_path):
    # Exercise the actual subprocess protocol without a StarCraft installation.
    package = tmp_path / "smac"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "env.py").write_text("""
class StarCraft2Env:
    def __init__(self,seed,**kwargs):
        self.seed = seed
    def get_env_info(self):
        return dict(n_agents=1, n_actions=2, obs_shape=1)
    def reset(self):
        self.i = self.seed
    def step(self, actions):
        if actions != [1]:
            raise ValueError("Bad action")
        self.i += 1
        return 1, False, {}
    def get_obs(self):
        return [[self.i]]
    def get_avail_actions(self):
        return [[0, 1]]
    def close(self):
        pass
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.delenv("MAJEPA_ENV_PYTHON", raising=False)
    with Batch("MMM", [17, 3]) as batch:
        assert (batch.n_agents, batch.n_actions, batch.obs_shape) == (1, 2, (1,))
        assert [r["obs"].item() for r in batch.reset()] == [17, 3]
        rows = batch.step([[1], [0]], [False, True])
        assert [r["obs"].item() for r in rows] == [18, 3]
        assert [r["is_first"].item() for r in rows] == [False, True]
        with pytest.raises(RuntimeError, match="Bad action"):
            batch.step([[1], [0]], [False, False])


def test_ordered_lua_uses_a_private_checked_copy(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="only for Melting Pot"):
        Batch("MMM", [7], ordered_lua=True)
    module = "meltingpot/lua/modules"
    source = tmp_path / "native"
    (source / module).mkdir(parents=True)
    base = source / module / "base_simulation.lua"
    registry = source / module / "updater_registry.lua"
    base.write_text(
        "in pairs(self._variables.avatarObjects)\n" * 5 + "in pairs(avatarsPerSpawnGroup)"
    )
    registry.write_text("in pairs(updaterNames)\nin pairs(other)")
    target = tmp_path / "copy"
    versions = {"dm-meltingpot": "2.4.1", "dmlab2d": "1.0.2"}
    monkeypatch.setattr(meltingpot, "version", versions.get)
    meltingpot._ordered_scripts(source, target)
    assert "pairsByKeys" not in base.read_text() + registry.read_text()
    assert (target / module / base.name).read_text().count("pairsByKeys") == 6
    code = (target / module / registry.name).read_text()
    assert "pairsByKeys(updaterNames)" in code and "in pairs(other)" in code
    base.write_text("in pairs(other)")
    with pytest.raises(RuntimeError, match="layout"):
        meltingpot._ordered_scripts(source, tmp_path / "bad-layout")
    versions["dmlab2d"] = "0"
    with pytest.raises(RuntimeError, match="requires"):
        meltingpot._ordered_scripts(source, tmp_path / "bad-version")


def test_missing_game_dependency_names_the_worker_interpreter(monkeypatch):
    from majepa.envs.worker import serve

    def unavailable(*args):
        raise ImportError("Unavailable simulator")

    monkeypatch.setattr(meltingpot, "_make_game", unavailable)
    with pytest.raises(ImportError, match="dm-meltingpot.*MAJEPA_ENV_PYTHON"):
        serve(None, "coop_mining", 7, False)
