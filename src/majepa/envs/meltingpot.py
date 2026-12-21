"""Agent-local RGB frames and individual rewards from seeded Lab2D games."""

import shutil
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PLAYERS = {"coop_mining": 4, "commons_harvest__open": 7}


def _ordered_scripts(source, root):
    """Use Lab2D's sorted iterator only for maps that affect random draw order."""
    expected = {"dm-meltingpot": "2.4.1", "dmlab2d": "1.0.2"}
    if any(version(name) != release for name, release in expected.items()):
        raise RuntimeError("Ordered Lua requires dm-meltingpot 2.4.1 and dmlab2d 1.0.2")
    lua = Path("meltingpot/lua")
    dst = Path(root) / lua
    shutil.copytree(Path(source) / lua, dst, copy_function=shutil.copyfile)
    for module, keys in (
        ("base_simulation", {"self._variables.avatarObjects": 5, "avatarsPerSpawnGroup": 1}),
        ("updater_registry", {"updaterNames": 1}),
    ):
        path = dst / "modules" / (module + ".lua")
        code = path.read_text()
        for key, count in keys.items():
            target = f"in pairs({key})"
            if code.count(target) != count:
                raise RuntimeError(
                    f"Incompatible Melting Pot Lua layout in {path.name} for {key}"
                )
            code = code.replace(target, f'in require("common.tables").pairsByKeys({key})')
        path.write_text(code)


def _make_game(task, seed, root):
    from meltingpot import substrate
    from meltingpot.utils.substrates import builder
    from meltingpot.utils.substrates.wrappers import (
        discrete_action_wrapper,
        multiplayer_wrapper,
        observables_wrapper,
    )

    config = substrate.get_config(task)
    roles = ("default",) * PLAYERS[task]
    settings = config.lab2d_settings_builder(roles=roles, config=config)
    # The public substrate.build function provides no env_seed argument.
    if root is None:
        native = builder.builder(settings, env_seed=seed)
    else:
        # A worker owns a single game. Only its builder consults this temporary
        # override, and the reset closure retains the chosen script directory.
        original = builder._MELTINGPOT_ROOT
        _ordered_scripts(original, root)
        try:
            builder._MELTINGPOT_ROOT = root
            native = builder.builder(settings, env_seed=seed)
        finally:
            builder._MELTINGPOT_ROOT = original
    try:
        players = multiplayer_wrapper.Wrapper(
            observables_wrapper.ObservablesWrapper(native),
            individual_observation_names=("RGB",),
            global_observation_names=(),
        )
        return discrete_action_wrapper.Wrapper(players, action_table=config.action_set)
    except BaseException:
        native.close()
        raise


class MeltingPot:
    obs_shape = (44, 44, 3)

    def __init__(self, task, seed, *, ordered_lua=False):
        self.scripts = TemporaryDirectory(prefix="majepa-lua-") if ordered_lua else None
        try:
            self.game = _make_game(task, seed, self.scripts.name if self.scripts else None)
        except BaseException:
            if self.scripts:
                self.scripts.cleanup()
            raise
        self.n_agents = PLAYERS[task]
        self.n_actions = int(self.game.action_spec()[0].num_values)
        self.legal = np.ones((self.n_agents, self.n_actions), bool)
        self.present = np.ones((self.n_agents, 1), bool)

    def reset(self):
        self.steps = 0
        return self._row(self.game.reset(), first=True)

    def step(self, actions):
        self.steps += 1
        return self._row(self.game.step(actions.tolist()), first=False)

    def _row(self, timestep, first):
        raw = np.stack([player["RGB"] for player in timestep.observation])
        if raw.shape != (self.n_agents, 88, 88, 3) or raw.dtype != np.uint8:
            raise ValueError(f"Unexpected local RGB frames {raw.shape} {raw.dtype}")
        # Exact 2×2 area pooling, using half-up rounding in integer arithmetic.
        pixels = raw[:, ::2, ::2].astype(np.uint16)
        pixels += raw[:, 1::2, ::2]
        pixels += raw[:, ::2, 1::2]
        pixels += raw[:, 1::2, 1::2]
        rewards = (
            np.zeros((self.n_agents, 1), np.float32)
            if first
            else np.asarray(timestep.reward, np.float32).reshape(self.n_agents, 1)
        )
        terminal = bool(timestep.last() and np.all(np.asarray(timestep.discount) == 0))
        truncated = not terminal and (timestep.last() or self.steps >= 1000)
        return dict(
            obs=((pixels + 2) // 4).astype(np.uint8),
            rewards=rewards,
            agent_mask=self.present,
            avail_actions=self.legal,
            terminated=np.array([terminal]),
            truncated=np.array([truncated]),
            is_first=np.array([first]),
        )

    def close(self):
        try:
            self.game.close()
        finally:
            if self.scripts:
                self.scripts.cleanup()
