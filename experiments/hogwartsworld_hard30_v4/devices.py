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
