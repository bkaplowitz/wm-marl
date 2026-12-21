"""Native SMAC games. Keep the paper's finite-horizon and 5v5 settings."""

import numpy as np

V1 = tuple(
    "3m 8m 25m 5m_vs_6m 8m_vs_9m 10m_vs_11m 27m_vs_30m MMM MMM2 "
    "2s3z 3s5z 3s5z_vs_3s6z 3s_vs_3z 3s_vs_4z 3s_vs_5z 1c3s5z 2m_vs_1z "
    "corridor 6h_vs_8z 2s_vs_1sc so_many_baneling bane_vs_bane 2c_vs_64zg".split()
)
V2 = {
    "protoss_5_vs_5": (["stalker", "zealot", "colossus"], [0.45, 0.45, 0.1], []),
    "terran_5_vs_5": (["marine", "marauder", "medivac"], [0.45, 0.45, 0.1], ["medivac"]),
    "zerg_5_vs_5": (["zergling", "baneling", "hydralisk"], [0.45, 0.1, 0.45], ["baneling"]),
}


def _capabilities(task):
    units, weights, exceptions = V2[task]
    return dict(
        n_units=5,
        n_enemies=5,
        team_gen=dict(
            dist_type="weighted_teams",
            unit_types=units,
            weights=weights,
            exception_unit_types=exceptions,
            observe=True,
        ),
        start_positions=dict(dist_type="surrounded_and_reflect", p=0.5, map_x=32, map_y=32),
    )


def _seed_distributions(distributions, seed):
    # SMACv2 creates independent default_rng() instances, including inside
    # the reflected and surrounded start-position distributions.
    sequence = np.random.SeedSequence(seed)

    def visit(distribution):
        for key, value in sorted(vars(distribution).items()):
            if isinstance(value, np.random.Generator):
                setattr(distribution, key, np.random.default_rng(sequence.spawn(1)[0]))
            elif hasattr(value, "generate"):
                visit(value)

    for name in sorted(distributions):
        visit(distributions[name])


def _make_game(task, seed):
    options = dict(
        seed=seed, difficulty="7", step_mul=8, game_version="4.10.0", continuing_episode=False
    )
    # Importing both native packages together double-registers PySC2 maps.
    if task in V2:
        from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper

        game = StarCraftCapabilityEnvWrapper(
            **options,
            map_name="10gen_" + task.split("_")[0],
            obs_own_pos=True,
            use_unit_ranges=True,
            capability_config=_capabilities(task),
        )
        _seed_distributions(game.env_key_to_distribution_map, seed)
        return game

    from smac.env import StarCraft2Env

    return StarCraft2Env(map_name=task, **options)


class SMAC:
    def __init__(self, task, seed):
        self.game = _make_game(task, seed)
        info = self.game.get_env_info()
        self.n_agents = info["n_agents"]
        self.n_actions = info["n_actions"]
        self.obs_shape = (info["obs_shape"],)

    def reset(self):
        self.game.reset()
        return self._row(0.0, False, {}, first=True)

    def step(self, actions):
        reward, done, info = self.game.step(actions.tolist())
        # Native SC2 protocol failures restart the engine and return (0, True, {}).
        if done and reward == 0 and not info:
            raise RuntimeError("StarCraft II lost the connection during a transition")
        return self._row(reward, done, info, first=False)

    def _row(self, reward, done, info, first):
        obs = np.asarray(self.game.get_obs(), dtype=np.float32)
        legal = np.asarray(self.game.get_avail_actions(), dtype=bool)
        if obs.shape != (self.n_agents, *self.obs_shape) or legal.shape != (
            self.n_agents,
            self.n_actions,
        ):
            raise ValueError(
                f"Inconsistent SMAC observations {obs.shape} or actions {legal.shape}"
            )
        if not legal.any(axis=1).all():
            raise ValueError("A SMAC agent has no legal action")
        # Both SMAC versions reserve action zero (no-op) for dead units.
        alive = ~legal[:, :1]
        obs[~alive[:, 0]] = 0
        # Only an explicit continuing-task cap admits bootstrapping. A finite
        # cap has no episode_limit flag and ends the return like a win or loss.
        truncated = bool(info.get("episode_limit", False))
        return dict(
            obs=obs,
            avail_actions=legal,
            agent_mask=alive,
            rewards=np.full((self.n_agents, 1), reward, np.float32),
            terminated=np.array([done and not truncated], bool),
            truncated=np.array([truncated]),
            is_first=np.array([first]),
            log_battle_won=bool(info.get("battle_won", False)),
        )

    def close(self):
        self.game.close()
