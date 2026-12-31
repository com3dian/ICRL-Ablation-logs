from functools import lru_cache
from itertools import product

from experiments.hogwartsworld_hard30 import devices as v3


class Network(v3.Network):
    def setup(self):
        super().setup()
        self.commands.extend("absorb 50 " + x for x in self.rooms)
        self.losses = 0

    def tick(self):
        if self.tank == 5 and self.full >= 1:
            self.losses += 1
        return super().tick()

    def act(self, a):
        obs = super().act(a)
        if not self.success:
            gap = sum(
                max(0, 4 - n, n - (5 if x in self.rooms[::3] else 4)) for x, n in self.levels.items()
            )
            hits = sum(self.normal(x) for x in self.rooms)
            self.score = max(
                0,
                60
                - 2 * gap
                + 3 * hits
                + 6 * (hits == 8 and not self.tank)
                - 5 * (len(self.fuses) + self.losses),
            )
        return obs


DIALS = tuple(product(*(range(len(x)) for x in v3.Machine.settings)))


@lru_cache(maxsize=4096)
def candidates(v, stage, memory):
    """Output-valid dial sets for an activation with this exact thermal state."""
    lo, hi, maximum, f = v3.Machine.targets[stage]
    valid = []
    for d in DIALS:
        (light, temp, freq), new = v3.Machine.fire(v, d, memory)
        if freq == f and temp <= maximum and lo <= light <= hi:
            valid.append((d, new))
    return tuple(valid)


def preparations(memory):
    heat, c, charge, d = memory
    yield 0, memory
    if heat:
        yield 1, (0, c, charge, d)
    if c != -1:
        yield 1, (heat, -1, 0, -1)
        if heat:
            yield 2, (0, -1, 0, -1)


@lru_cache(maxsize=16384)
def remaining(v, stage, dials, memory):
    """Shortest continuation using dial edits, cool/purge and successful firings."""
    if stage == 3:
        return 0
    return min(
        (
            prep + 1 + sum(x != y for x, y in zip(dials, d)) + remaining(v, stage + 1, d, new)
            for prep, m in preparations(memory)
            for d, new in candidates(v, stage, m)
        ),
        default=100,
    )


class Machine(v3.Machine):
    def act(self, a):
        obs = self.apply(a)
        if self.success:
            return obs
        # Prefer compatible settings that can still finish all stages in budget.
        # Heat management gets credit even before the next dial changes.
        best = 0
        for prep, m in preparations(self.memory):
            for d, new in candidates(self.v, self.stage, m):
                matches = sum(x == y for x, y in zip(self.dials, d))
                cost = prep + 5 - matches + remaining(self.v, self.stage + 1, d, new)
                best = max(
                    best,
                    (4 + int(cost <= self.limit - self.steps)) * matches
                    + 2 * (prep == 0 and None not in self.dials),
                )
        # Keep a small gradient for near misses. A complete valid setup earns 25.
        near = 0
        if None not in self.dials:
            near = 3 * self.alignment(self.dials) // 22
        self.score = 30 * self.stage + best + near
        return obs


@lru_cache(maxsize=1024)
def _edit_costs(dials):
    return {d: sum(a != b for a, b in zip(dials, d)) for d in DIALS}


@lru_cache(maxsize=6)
def _relaxed_targets(v, stage):
    # Free cooling and arbitrary residue/charge can only shorten the route.
    # This includes every possible successful firing, even after misfires.
    return frozenset(
        d for crystal, charge, direction in product(range(4), (0, 8), range(2))
        for d, _ in candidates(v, stage, (0, crystal, charge, direction))
    )


@lru_cache(maxsize=8192)
def _lower_bound(v, stage, dials):
    if stage == 3:
        return 0
    costs = _edit_costs(dials)
    return min(costs[d] + 1 + _lower_bound(v, stage + 1, d) for d in _relaxed_targets(v, stage))


@lru_cache(maxsize=65536)
def _shorter(v, stage, dials, memory, best):
    """Return min(best, exact distance). Each recursive call spends at least one step."""
    if stage == 3:
        return 0
    lower = _lower_bound(v, stage, dials)
    if lower >= best:
        return best
    # Between firings the edits, cool and purge commute. Only the final
    # settings matter, so search whole firing intervals instead of commands.
    costs = _edit_costs(dials)
    for prep, state in preparations(memory):
        if prep + lower >= best:
            continue
        hits = dict(candidates(v, stage, state))
        for d, new in hits.items():
            cost = prep + costs[d] + 1
            if cost + _lower_bound(v, stage + 1, d) < best:
                best = cost + _shorter(v, stage + 1, d, new, best - cost)
        if prep + 1 + lower >= best:
            continue
        for d, edits in costs.items():
            cost = prep + edits + 1
            if d not in hits and cost + _lower_bound(v, stage, d) < best:
                _, new = v3.Machine.fire(v, d, state)
                best = cost + _shorter(v, stage, d, new, best - cost)
    return best


def device_distance(v, stage, dials, memory):
    # The legacy success-only planner gives a feasible upper bound.
    return _shorter(v, stage, dials, memory, remaining(v, stage, dials, memory))


class DistanceMachine(v3.Machine):
    def setup(self):
        super().setup()
        self.distance = device_distance(self.v, self.stage, tuple(self.dials), self.memory)

    def act(self, a):
        stage, before = self.stage, self.distance
        obs = self.apply(a)
        if self.success:
            self.distance = 0
            return obs
        self.distance = device_distance(self.v, self.stage, tuple(self.dials), self.memory)
        self.score += 4 * (before - self.distance)
        if self.stage != stage:
            self.score += 15 if self.stage == 1 else 20
        elif a == "activate" and self.distance >= before:
            self.score -= 5
        # Exact slack cannot increase, so this boundary is crossed at most once.
        budget = self.limit - self.steps
        if before <= budget + 1 and self.distance > budget:
            self.score -= 10
        return obs
