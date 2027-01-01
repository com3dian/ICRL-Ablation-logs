"""HogwartsWorld Hard 30 V4. The original Hard 10 stays independently selectable."""

from experiments.hogwartsworld_hard10 import TASKS as FIRST_TEN
from experiments.hogwartsworld_hard30.field import Fig

from .design import Broom, FeasibleBroom, GlobalWands, Phoenix, ReachablePhoenix, Wands
from .devices import DistanceMachine, Machine, Network
from .evidence import EvidenceLifespans, ExplorationSampling, Lifespans, OriginalUnicorn, Sampling, Unicorn
from .family import Tapestry
from .field import Accident, Nursery
from .missions import Mission, NamedMission, NamedMissionV42, ReversibleVault, Stairs, Vault
from .navigation import DistanceLock, DistanceMaze, GuidedLibrary
from .v5 import V5_POLICY, V5_SCORERS
from .optics import GuidedOptics, NamedOptics, Optics

TASKS = {
    **FIRST_TEN,
    "rune-lock": DistanceLock,
    "triwizard-maze": DistanceMaze,
    "restricted-section": GuidedLibrary,
    "shrivelfig-cross": Fig,
    "mandrake-nursery": Nursery,
    "unicorn-ages": Unicorn,
    "greenhouse-incident": Accident,
    "moving-staircases": Stairs,
    "wand-matching-named": GlobalWands,
    "wand-matching-blind": GlobalWands,
    "biological-lifespans": EvidenceLifespans,
    "phoenix-cycles": ReachablePhoenix,
    "lifespan-sampling": ExplorationSampling,
    "potion-mission-named": NamedMission,
    "potion-mission-blind": Mission,
    "penknife-vault": ReversibleVault,
    "inheritance-named": Tapestry,
    "inheritance-blind": Tapestry,
    "energy-network": Network,
    "broom-engineering": FeasibleBroom,
    "optics-named": GuidedOptics,
    "optics-blind": GuidedOptics,
    "ancient-device": DistanceMachine,
}


CURRENT_POLICY = "hogwarts_hard30_delta_v4_13"
V412_SCORERS = {"ancient-device": Machine}
V411_SCORERS = {**V412_SCORERS, "optics-named": NamedOptics, "optics-blind": Optics}
V410_SCORERS = {**V411_SCORERS, "broom-engineering": Broom}
V49_SCORERS = {**V410_SCORERS, "penknife-vault": Vault}
V48_SCORERS = {**V49_SCORERS, "lifespan-sampling": Sampling}
V47_SCORERS = {**V48_SCORERS, "phoenix-cycles": Phoenix}
V46_SCORERS = {**V47_SCORERS, "wand-matching-named": Wands, "wand-matching-blind": Wands}
V45_SCORERS = {**V46_SCORERS, "restricted-section": FIRST_TEN["restricted-section"]}
V44_SCORERS = {**V45_SCORERS, "triwizard-maze": FIRST_TEN["triwizard-maze"]}
V43_SCORERS = {**V44_SCORERS, "rune-lock": FIRST_TEN["rune-lock"]}
V41_SCORERS = {**V43_SCORERS, "biological-lifespans": Lifespans, "potion-mission-named": Mission}
SCORER_OVERRIDES = {
    "hogwarts_hard30_delta_v4": {**V41_SCORERS, "unicorn-ages": OriginalUnicorn, "optics-named": Optics},
    "hogwarts_hard30_delta_v4_1": V41_SCORERS,
    "hogwarts_hard30_delta_v4_2": {**V43_SCORERS, "potion-mission-named": NamedMissionV42},
    "hogwarts_hard30_delta_v4_3": V43_SCORERS,
    "hogwarts_hard30_delta_v4_4": V44_SCORERS,
    "hogwarts_hard30_delta_v4_5": V45_SCORERS,
    "hogwarts_hard30_delta_v4_6": V46_SCORERS,
    "hogwarts_hard30_delta_v4_7": V47_SCORERS,
    "hogwarts_hard30_delta_v4_8": V48_SCORERS,
    "hogwarts_hard30_delta_v4_9": V49_SCORERS,
    "hogwarts_hard30_delta_v4_10": V410_SCORERS,
    "hogwarts_hard30_delta_v4_11": V411_SCORERS,
    "hogwarts_hard30_delta_v4_12": V412_SCORERS,
    CURRENT_POLICY: {},
    V5_POLICY: V5_SCORERS,
}


def make(task, variation=0, limit=15, *, original_scoring=False, policy=CURRENT_POLICY, enchanted=False):
    if isinstance(task, int) and 1 <= task <= len(TASKS):
        task = list(TASKS)[task - 1]
    if task not in TASKS:
        raise ValueError(f"Unknown Hard 30 task: {task}")
    if original_scoring:
        policy = "hogwarts_hard30_delta_v4"
    world = SCORER_OVERRIDES[policy].get(task, TASKS[task])
    if enchanted:
        from .v6 import enchanted_world
        world = enchanted_world(world)
    return world(list(TASKS).index(task) + 1, task, variation, limit)


def load_envs(count, config, *, original_scoring=False, policy=CURRENT_POLICY, enchanted=False):
    names = config.task_names or list(TASKS)
    if not 1 <= count <= len(names) or len(set(names)) != len(names):
        raise ValueError("Choose 1 to 30 unique Hard 30 tasks.")
    return [
        make(name, config.variation_idx, config.max_env_steps, original_scoring=original_scoring,
             policy=policy, enchanted=enchanted)
        for name in names[:count]
    ]
