"""One isolated CPU subprocess per game, with synchronous ordered collection."""

import os
import subprocess
import sys
from multiprocessing import Pipe
from pathlib import Path

import numpy as np

from .meltingpot import PLAYERS


class Batch:
    def __init__(self, task: str, seeds: list[int], *, ordered_lua: bool = False):
        if ordered_lua and task not in PLAYERS:
            raise ValueError("Ordered Lua is available only for Melting Pot")
        if not seeds:
            raise ValueError("At least one simulator seed is required")
        self._workers = []
        # The simulator interpreter needs only this package's sources, NumPy
        # and the requested game. Never let its libraries allocate the GPU.
        python = os.getenv("MAJEPA_ENV_PYTHON", sys.executable)
        script = Path(__file__).with_name("worker.py")
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            TF_NUM_INTRAOP_THREADS="1",
            TF_NUM_INTEROP_THREADS="1",
        )
        env.pop("XLA_FLAGS", None)
        try:
            for seed in seeds:
                local, remote = Pipe()
                with remote:
                    command = [python, "-P", script, task, str(seed), str(remote.fileno())]
                    if ordered_lua:
                        command.append("--ordered-lua")
                    proc = subprocess.Popen(command, pass_fds=(remote.fileno(),), env=env)
                self._workers.append((local, proc))
            specs = self._receive()
            if any(spec != specs[0] for spec in specs):
                raise ValueError(f"Worker specifications differ {specs}")
            self.n_agents, self.n_actions, self.obs_shape = specs[0]
        except BaseException:
            self.close()
            raise

    def _receive(self):
        results = []
        for index, (pipe, _) in enumerate(self._workers):
            if not pipe.poll(180):
                raise TimeoutError(f"Environment worker {index} timed out")
            try:
                reply = pipe.recv()
            except EOFError as error:
                raise RuntimeError(f"Environment worker {index} exited") from error
            if isinstance(reply, str):
                raise RuntimeError(f"Environment worker {index} failed\n{reply}")
            results.append(reply)
        return results

    def reset(self):
        for pipe, _ in self._workers:
            pipe.send(None)
        return self._receive()

    def step(self, actions, reset):
        actions, reset = np.asarray(actions), np.asarray(reset)
        size = len(self._workers)
        if actions.shape != (size, self.n_agents) or reset.shape != (size,):
            raise ValueError(f"Expected actions {(size, self.n_agents)} and resets {(size,)}")
        for (pipe, _), act, first in zip(self._workers, actions, reset):
            pipe.send(None if first else act)
        return self._receive()

    def close(self):
        for pipe, _ in self._workers:
            pipe.close()
        for _, proc in self._workers:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self._workers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
