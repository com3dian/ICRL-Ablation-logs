"""HogwartsWorld Hard 30 V4. The original Hard 10 stays independently selectable."""

from experiments.hogwartsworld_hard10 import TASKS as FIRST_TEN
from experiments.hogwartsworld_hard30.field import Fig

from .design import Broom, Phoenix, Wands
from .devices import Machine, Network
from .evidence import EvidenceLifespans, Lifespans, OriginalUnicorn, Sampling, Unicorn
from .family import Tapestry
from .field import Accident, Nursery
from .missions import Mission, NamedMission, Stairs, Vault
from .optics import NamedOptics, Optics

TASKS = {
    **FIRST_TEN,
    "shrivelfig-cross": Fig,
    "mandrake-nursery": Nursery,
    "unicorn-ages": Unicorn,
    "greenhouse-incident": Accident,
    "moving-staircases": Stairs,
    "wand-matching-named": Wands,
    "wand-matching-blind": Wands,
    "biological-lifespans": EvidenceLifespans,
    "phoenix-cycles": Phoenix,
    "lifespan-sampling": Sampling,
    "potion-mission-named": NamedMission,
    "potion-mission-blind": Mission,
    "penknife-vault": Vault,
    "inheritance-named": Tapestry,
    "inheritance-blind": Tapestry,
    "energy-network": Network,
    "broom-engineering": Broom,
    "optics-named": NamedOptics,
    "optics-blind": Optics,
    "ancient-device": Machine,
}


CURRENT_POLICY = "hogwarts_hard30_delta_v4_2"
V41_SCORERS = {"biological-lifespans": Lifespans, "potion-mission-named": Mission}
SCORER_OVERRIDES = {
    "hogwarts_hard30_delta_v4": {**V41_SCORERS, "unicorn-ages": OriginalUnicorn, "optics-named": Optics},
    "hogwarts_hard30_delta_v4_1": V41_SCORERS,
    CURRENT_POLICY: {},
}


def make(task, variation=0, limit=15, *, original_scoring=False, policy=CURRENT_POLICY):
    if isinstance(task, int) and 1 <= task <= len(TASKS):
        task = list(TASKS)[task - 1]
    if task not in TASKS:
        raise ValueError(f"Unknown Hard 30 task: {task}")
    if original_scoring:
        policy = "hogwarts_hard30_delta_v4"
    world = SCORER_OVERRIDES[policy].get(task, TASKS[task])
    return world(list(TASKS).index(task) + 1, task, variation, limit)


def load_envs(count, config, *, original_scoring=False, policy=CURRENT_POLICY):
    names = config.task_names or list(TASKS)
    if not 1 <= count <= len(names) or len(set(names)) != len(names):
        raise ValueError("Choose 1 to 30 unique Hard 30 tasks.")
    return [
        make(name, config.variation_idx, config.max_env_steps, original_scoring=original_scoring, policy=policy)
        for name in names[:count]
    ]
