"""HogwartsWorld Hard 30 V4. The original Hard 10 stays independently selectable."""

from experiments.hogwartsworld_hard10 import TASKS as FIRST_TEN
from experiments.hogwartsworld_hard30.field import Fig

from .design import Broom, Phoenix, Wands
from .devices import Machine, Network
from .evidence import Lifespans, Sampling, Unicorn
from .family import Tapestry
from .field import Accident, Nursery
from .missions import Mission, Stairs, Vault
from .optics import Optics

TASKS = {
    **FIRST_TEN,
    "shrivelfig-cross": Fig,
    "mandrake-nursery": Nursery,
    "unicorn-ages": Unicorn,
    "greenhouse-incident": Accident,
    "moving-staircases": Stairs,
    "wand-matching-named": Wands,
    "wand-matching-blind": Wands,
    "biological-lifespans": Lifespans,
    "phoenix-cycles": Phoenix,
    "lifespan-sampling": Sampling,
    "potion-mission-named": Mission,
    "potion-mission-blind": Mission,
    "penknife-vault": Vault,
    "inheritance-named": Tapestry,
    "inheritance-blind": Tapestry,
    "energy-network": Network,
    "broom-engineering": Broom,
    "optics-named": Optics,
    "optics-blind": Optics,
    "ancient-device": Machine,
}


def make(task, variation=0, limit=15):
    if isinstance(task, int) and 1 <= task <= len(TASKS):
        task = list(TASKS)[task - 1]
    if task not in TASKS:
        raise ValueError(f"Unknown Hard 30 task: {task}")
    return TASKS[task](list(TASKS).index(task) + 1, task, variation, limit)


def load_envs(count, config):
    names = config.task_names or list(TASKS)
    if not 1 <= count <= len(names) or len(set(names)) != len(names):
        raise ValueError("Choose 1 to 30 unique Hard 30 tasks.")
    return [make(name, config.variation_idx, config.max_env_steps) for name in names[:count]]
