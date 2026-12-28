"""HogwartsWorld Hard 10. Solver code lives outside the runner."""

from .lab import Diagnosis, Horcrux, Mandrake, Potion
from .navigation import Library, Lock, Maze
from .workshop import Care, Repair, Ritual

TASKS = {
    "invisibility-potion": Potion,
    "mandrake-cultivation": Mandrake,
    "three-horcruxes": Horcrux,
    "rune-lock": Lock,
    "poison-diagnosis": Diagnosis,
    "triwizard-maze": Maze,
    "time-turner": Repair,
    "creature-care": Care,
    "ritual-circle": Ritual,
    "restricted-section": Library,
}


def make(task, variation=0, limit=15):
    if isinstance(task, int) and 1 <= task <= len(TASKS):
        task = list(TASKS)[task - 1]
    if task not in TASKS:
        raise ValueError(f"Unknown Hard 10 task: {task}")
    return TASKS[task](list(TASKS).index(task) + 1, task, variation, limit)


def load_envs(count, config):
    names = config.task_names or list(TASKS)
    if not 1 <= count <= len(names) or len(set(names)) != len(names):
        raise ValueError("Choose 1 to 10 unique Hard 10 tasks.")
    return [make(name, config.variation_idx, config.max_env_steps) for name in names[:count]]
