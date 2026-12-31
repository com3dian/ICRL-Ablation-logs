"""Use the V3 simulator for all beams, logs, activation and alarms."""

from copy import copy
from functools import lru_cache
from itertools import product

from experiments.hogwartsworld_hard30.optics import Optics as Base


class Optics(Base):
    def possible(self, k, r, c, dr, dc, power, magic, bounces, stock):
        # Trace one color optimistically, allowing unused mirrors in empty cells.
        # This is local guidance, not a simultaneous three-color solver.
        if not magic or power < {"R": 20, "G": 15, "B": 25}[k]:
            return False
        tile = self.board["abcde"[r] + str(c + 1)]
        if tile in "#XRGB":
            return tile == k and (k != "G" or bounces == 2)
        x = "abcde"[r] + str(c + 1)
        tool, angle = self.tools.get(x, ("", None))
        choices = [(tool, angle, stock)]
        if not tool:
            for i, t in enumerate(("mirror", "magic")):
                if stock[i]:
                    left = list(stock)
                    left[i] -= 1
                    choices.extend((t, a, left) for a in ("slash", "back"))
        for t, a, left in choices:
            u, w = dr, dc
            n = bounces
            energy = power
            if t in ("mirror", "magic", "split"):
                if t == "mirror":
                    if self.source == 2:
                        continue
                    energy -= 5
                if t == "split":
                    energy = energy * 45 // 100
                u, w = (-dc, -dr) if a == "slash" else (dc, dr)
                n += 1
            if n > 2:
                continue
            if (
                0 <= r + u < 5
                and 0 <= c + w < 5
                and self.possible(k, r + u, c + w, u, w, energy - 2, magic, n, left)
            ):
                return True
        return False

    def trace(self):
        rays = []
        lit, _, alarm, logs = super().trace(lambda *args: rays.append(args))
        if self.source not in (0, 2):
            return lit, 0, alarm, logs
        progress = dict.fromkeys("RGB", 0)
        stock = self.stock()
        for k, r, c, dr, dc, energy, magic, n in rays:
            if k in lit:
                progress[k] = 18
            elif (r, c) == self.targets[k] and (k != "G" or n == 2):
                progress[k] = 15
            elif self.possible(k, r, c, dr, dc, energy, magic, n, (stock["mirror"], stock["magic"])):
                progress[k] = max(progress[k], min(12, 4 + 4 * n))
        score = self.setup_credit(rays, progress) + sum(progress.values())
        return lit, max(0, score - 20 * alarm), alarm, logs

    def setup_credit(self, rays, progress):
        score = 12 if self.source == 0 else 8
        if (self.source == 2 and rays) or self.tools.get("c2", ("",))[0] == "converter":
            score += 8
        if rays:
            score += 8
        return score

    def act(self, a):
        obs = super().act(a)
        if a == "activate" and len(self.lit) == 3 and not self.finished:
            self.score += 1
        return obs


class NamedOptics(Optics):
    def setup_credit(self, rays, progress):
        # A prism at the entrance blocks conversion or sends a ray into the wall.
        # Removing it must improve the score even before the next test shot.
        entrance = self.tools.get("c2", ("",))[0]
        if entrance == "prism":
            return 0
        score = 12 if self.source == 0 else 8
        if self.source == 0 and entrance == "converter":
            score += 8
        # Independent ray checks are guidance, not a joint feasibility proof.
        if all(progress.values()):
            score += 8
        return score


def _routes(world, origin, direction, goal, turns, seen=frozenset()):
    """Simple geometric paths. Power, crossings and split branches are checked later."""
    r, c = origin
    dr, dc = direction
    pos = r + dr, c + dc
    if not all(0 <= n < 5 for n in pos) or pos in seen:
        return
    cell = "abcde"[pos[0]] + str(pos[1] + 1)
    tile = world.board[cell]
    if tile != ".":
        if tile == goal and (goal != "G" or turns == 0):
            yield {}
        return
    if goal == "prism":
        yield {cell: ("prism", direction)}
    seen = seen | {pos}
    for path in _routes(world, pos, direction, goal, turns, seen):
        yield {cell: None, **path}
    if turns:
        for angle, dest in (("slash", (-dc, -dr)), ("back", (dc, dr))):
            for path in _routes(world, pos, dest, goal, turns - 1, seen):
                yield {cell: angle, **path}


def _combine(world, path, beams, left):
    if not beams:
        yield path
        return
    target, origin, direction = beams[0]
    for branch in _routes(world, origin, direction, target, 2 if target == "G" else left):
        if any(path[x] != branch[x] for x in path.keys() & branch.keys()):
            continue
        count = sum(x not in path and a is not None for x, a in branch.items())
        if count <= left:
            yield from _combine(world, {**path, **branch}, beams[1:], left - count)


def _layouts(world):
    turns = sum(world.limits[t] for t in ("mirror", "magic", "split"))
    for path in _routes(world, (2, 0), (0, 1), "prism", turns):
        prism = next(reversed(path))
        pos = ord(prism[0]) - 97, int(prism[1]) - 1
        dr, dc = path[prism][1]
        sign = 1 - 2 * world.v
        directions = ((dr, dc), (-dc * sign, dr * sign), (dc * sign, -dr * sign))
        beams = [(k, pos, direction) for k, direction in zip("GRB", directions)]
        left = turns - sum(isinstance(a, str) for a in path.values())
        for layout in _combine(world, path, beams, left):
            yield prism, layout


def _wins(world):
    lit, _, alarm, _ = world.trace()
    return len(lit) == 3 and not alarm


@lru_cache(maxsize=2)
def winning_layouts(variation):
    """Build shared scoring references, never a restriction on physical success."""
    world = Base(28, "optics-named", variation, 15)
    solutions = []
    for prism, layout in _layouts(world):
        bends = [x for x, angle in layout.items() if isinstance(angle, str)]
        for source, (color, _, penetrates) in enumerate(world.sources):
            if color != "white":
                continue
            world.source = source
            for kinds in product(("mirror", "magic", "split"), repeat=len(bends)):
                tools = {x: (kind, layout[x]) for x, kind in zip(bends, kinds)}
                tools[prism] = ("prism", None)
                if not penetrates:
                    if "c2" in tools:
                        continue
                    tools["c2"] = ("converter", None)
                world.tools = tools
                if min(world.stock().values()) < 0:
                    continue
                if _wins(world):
                    solutions.append((source, tools, frozenset(layout)))
                    continue
                for cell in layout.keys() - tools.keys():
                    world.tools = {**tools, cell: ("lens", None)}
                    if _wins(world):
                        solutions.append((source, world.tools, frozenset(layout)))
    return tuple(solutions)


@lru_cache(maxsize=8192)
def _component_credit(variation, index, cell, item):
    source, tools, path = winning_layouts(variation)[index]
    kind, _ = item
    if tools.get(cell) == item:
        return 10 if kind in ("prism", "converter") else 0 if kind == "lens" else 5
    # An out-of-place unique tool can exhaust stock even off the ray path.
    trial = Base(28, "optics-named", variation, 15)
    trial.source = source
    trial.tools = {**tools, cell: item}
    if min(trial.stock().values()) < 0 or (cell in path and not _wins(trial)):
        return -5
    return 0


class GuidedOptics(Base):
    def setup(self):
        super().setup()
        self.routes_seen = set()
        self.targets_seen = set()
        self.discovery_credit = 0

    def restore_history(self, history):
        # Reconstruct only committed shots. Unfinished actions are replayed
        # separately by the runner, including after a checkpoint restart.
        replay = copy(self)
        for attempt in history:
            replay.reset()
            for step in attempt["steps"]:
                replay.step(step["action"])
            self.routes_seen.update(replay.routes_seen)
            self.targets_seen.update(replay.targets_seen)

    def layout_credit(self):
        return max(
            10 * (source == self.source)
            + sum(_component_credit(self.v, i, cell, item) for cell, item in self.tools.items())
            for i, (source, _, _) in enumerate(winning_layouts(self.v))
        )

    def discover(self):
        # Follow the simulator's visits backwards from each matching crystal.
        # Geometry, not tool identity or power, distinguishes effective routes.
        rays = []
        Base.trace(self, lambda *ray: rays.append(ray))
        for i, (color, r, c, dr, dc, power, _, turns) in enumerate(rays):
            if (r, c) != self.targets[color] or (color == "G" and turns != 2):
                continue
            if color not in self.targets_seen:
                self.targets_seen.add(color)
                self.discovery_credit += 1
            if power < {"R": 20, "G": 15, "B": 25}[color]:
                continue
            path = [(r, c)]
            for k, y, x, dy, dx, *_ in reversed(rays[:i]):
                if k == color and (y, x) == (r - dr, c - dc):
                    path.append((y, x))
                    r, c, dr, dc = y, x, dy, dx
            key = color, tuple(path), (r - dr, c - dc)
            if key not in self.routes_seen:
                self.routes_seen.add(key)
                self.discovery_credit += 1
        self.discovery_credit = min(9, self.discovery_credit)

    def act(self, a):
        before = self.score
        obs = super().act(a)
        if self.success:
            return obs
        if self.finished:
            self.score = before - 20
            return obs
        if a == "activate" and self.source is not None:
            self.discover()
        self.score = (self.layout_credit() + self.discovery_credit
                      + 10 * len(self.lit) + 10 * (len(self.lit) == 3))
        return obs
