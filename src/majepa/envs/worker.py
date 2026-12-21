"""Private simulator process. An empty command resets, EOF closes the game."""

import random
import sys
import traceback
from contextlib import closing
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np


def serve(pipe, task, seed, ordered_lua):
    from majepa.envs import family
    from majepa.envs.meltingpot import MeltingPot
    from majepa.envs.smac import SMAC

    random.seed(seed)
    np.random.seed(seed)
    suite = family(task)
    try:
        if suite == "meltingpot":
            game = MeltingPot(task, seed, ordered_lua=ordered_lua)
        else:
            game = SMAC(task, seed)
    except ImportError as error:
        package = {
            "smacv1": "oxwhirl/smac",
            "smacv2": "oxwhirl/smacv2",
            "meltingpot": "dm-meltingpot==2.4.1 and dmlab2d==1.0.2",
        }[suite]
        error.add_note(
            f"Install {package} in {sys.executable} or point MAJEPA_ENV_PYTHON "
            "at the simulator's Python 3.11 interpreter."
        )
        raise
    with closing(game) as env:
        pipe.send((env.n_agents, env.n_actions, env.obs_shape))
        while True:
            try:
                action = pipe.recv()
            except EOFError:
                return
            pipe.send(env.reset() if action is None else env.step(action))


if __name__ == "__main__":
    # Keep simulator packages ahead of the learner site-packages directory.
    # -P also keeps the local meltingpot.py from masking dm-meltingpot.
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    with Connection(int(sys.argv[3])) as pipe:
        try:
            serve(pipe, sys.argv[1], int(sys.argv[2]), "--ordered-lua" in sys.argv[4:])
        except Exception:
            pipe.send(traceback.format_exc())
