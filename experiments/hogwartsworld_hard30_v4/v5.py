"""Goal-distance feedback for seven tasks. Simulator transitions remain native."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product

from experiments.hogwartsworld_hard10.workshop import Care

from .design import FeasibleBroom
from .devices import DistanceMachine
from .field import Accident, Nursery
from .missions import ReversibleVault
from .navigation import GuidedLibrary, _EXIT_DISTANCE

V5_POLICY = "hogwarts_hard30_delta_v5"


class GoalDistance:
    """Keep the original score private because some worlds use it to decide success."""

    def setup(self):
        super().setup()
        self.native_score = self.score
        self.initial_distance = self.steps_left()

    def over_budget(self, remaining):
        return remaining > self.limit - self.steps

    def act(self, command):
        self.score = self.native_score
        observation = super().act(command)
        self.native_score = self.score
        if self.success:
            self.score = 100
            return observation

        remaining = self.steps_left() if not self.finished else None
        if remaining is None:
            self.score = -30
        else:
            start = self.initial_distance or self.limit + 1
            progress = start - remaining
            # One point per consumed command breaks ties between detours and shorter paths.
            self.score = min(90, 90 * progress // start - self.steps)
            if self.over_budget(remaining):
                # Even past the deadline, distinguish near misses from stalls.
                self.score = min(self.score, -10 - remaining)
            self.score = max(-30, self.score)
        return observation


@lru_cache(maxsize=2)
def healthy_menus(variation):
    world = Care(8, "creature-care", variation, 15)
    options = []
    for animal, foods in world.diets.items():
        valid = []
        for pair in product(foods, repeat=2):
            world.meals[animal] = dict(zip(("morning", "evening"), pair))
            if world.healthy(animal):
                valid.append(pair)
        options.append(valid)
    return tuple(menu for menu in product(*options)
                 if not Counter(food for pair in menu for food in pair) - Counter(world.stock))


class MealPlan(GoalDistance, Care):
    def steps_left(self):
        evening = self.period == "evening"
        fed = {animal for animal, meals in self.meals.items() if self.period in meals}
        if "hippogriff" in fed and "bowtruckle" not in fed:
            return None
        for menu in healthy_menus(self.v):
            missing = Counter()
            for animal, pair in zip(self.diets, menu):
                for period, food in zip(("morning", "evening"), pair):
                    meal = self.meals[animal].get(period)
                    if meal is None and (not evening or period == "evening"):
                        missing[food] += 1
                    elif meal != food:
                        break
                else:
                    continue
                break
            else:
                if not missing - Counter(self.stock):
                    return sum(missing.values()) + (1 if evening else 2)
        return None


class Escape(GoalDistance, GuidedLibrary):
    def steps_left(self):
        if self.remaining is not None:
            return self.remaining
        # The patrol planner found no way out in time. Keep a negative score
        # with a tie-break based on physical distance, including the return trip.
        distance = _EXIT_DISTANCE[self.pos]
        route = distance if self.book else 11 - distance + int(not self.unlocked)
        return route

    def over_budget(self, remaining):
        return self.remaining is None


@lru_cache(maxsize=2)
def safe_layouts(variation):
    world = Nursery(12, "mandrake-nursery", variation, 15)
    layouts = []
    for pots in permutations(range(1, 9), 5):
        world.pos = dict(zip("abcde", pots))
        if not world.stress():
            layouts.append(pots)
    return layouts


class Chorus(GoalDistance, Nursery):
    def steps_left(self):
        if not any(self.remaining.values()):
            return 1 if not self.risk else None
        # Estimate a stable plan: move directly to a stress-free habitat, then
        # synchronize with sleep and fertilizer. Temporary stress can also delay growth.
        moves = min(sum(self.pos[x] != p for x, p in zip("abcde", layout))
                    for layout in safe_layouts(self.v))
        dates = []
        for plant, days in self.remaining.items():
            delay = ("sleep", plant) in self.effects
            boost = not delay and ("feed", plant) in self.effects
            dates.append(days + int(delay) - int(boost))
        costs = []
        for nights in range(max(1, max(dates) - self.magic["feed"]), max(dates) + 1):
            feeds = sum(max(0, d - nights) for d in dates)
            sleeps = sum(max(0, nights - d) for d in dates)
            if feeds <= self.magic["feed"] and sleeps <= self.magic["sleep"]:
                costs.append(nights + feeds + sleeps)
        if not costs:
            # Stress can substitute for a missing sleep. Do not mark the state impossible.
            costs.append(max(dates) + sum(max(dates) - d for d in dates))
        return moves + min(costs) + 1


class Incident(GoalDistance, Accident):
    def steps_left(self):
        if self.fixed - self.roots:
            return None
        repairs = len(self.roots - self.fixed)
        marks = len(self.marked ^ self.roots)
        return repairs + marks + len(self.off) + int(not self.result) + 1


class VaultPlan(GoalDistance, ReversibleVault):
    def steps_left(self):
        if self.rod is not None and self.rod != self.rod_key:
            return None
        if self.stage == 4:
            return 1
        # Before picking the lock, wrong fittings must be removed and replaced.
        fittings = 0
        if self.stage < 2:
            fittings = sum(1 + int(actual is not None)
                           for actual, target in zip(self.tool, self.key) if actual != target)
        unlock = int(self.stage == 0) + int(not self.catch) + int(self.stage < 2)
        ground = int(self.rod is None) + int(not self.clamp) + int(self.stage < 3)
        if self.deadline and not self.clamp and self.steps >= self.deadline:
            return None
        weights = {100, 150, 200, 250, 300}
        clamps = [self.clamp] if self.clamp else [self.low, self.low + 50]
        for count in range(6):
            for clamp in clamps:
                available = weights - self.placed - {clamp}
                if any(sum(extra) + sum(self.placed) == self.target
                       for extra in combinations(available, count)):
                    return fittings + unlock + ground + count + 2
        return None


class CoursePlan(GoalDistance, FeasibleBroom):
    def steps_left(self):
        costs = []
        for parts, charms in self.winning_designs(self.v):
            replacements = sum(self.parts.get(i) != item for i, item in enumerate(parts))
            # Reinstalling the shaft resets wear, even when keeping the same wood.
            if self.parts.get(0) == parts[0] and self.wear:
                margin = self.performance(self.v, parts, charms)[-1]
                replacements += int(margin < self.wear + 1)
            spells = len(charms - self.mods) if self.mods <= charms else 1 + len(charms)
            costs.append(replacements + spells + 1)
        return min(costs)


class Signatures(GoalDistance, DistanceMachine):
    def steps_left(self):
        return self.distance


V5_SCORERS = {
    "creature-care": MealPlan,
    "restricted-section": Escape,
    "mandrake-nursery": Chorus,
    "greenhouse-incident": Incident,
    "penknife-vault": VaultPlan,
    "broom-engineering": CoursePlan,
    "ancient-device": Signatures,
}
