"""Vector and image tasks with one shared per-agent transition format."""

from .batch import Batch
from .meltingpot import PLAYERS
from .smac import V1, V2

TASKS = (*V1, *V2, *PLAYERS)
__all__ = ["Batch", "family", "TASKS"]


def family(task: str) -> str:
    if task in V1:
        return "smacv1"
    if task in V2:
        return "smacv2"
    if task in PLAYERS:
        return "meltingpot"
    raise ValueError(f"Unknown task {task!r}. Supported tasks are {TASKS}")
