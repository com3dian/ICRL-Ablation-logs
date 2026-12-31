"""Distance rewards over the original Hard 10 state transitions."""

from collections import defaultdict, deque
from copy import copy
from functools import lru_cache

from experiments.hogwartsworld_hard10.navigation import Library, Lock, Maze


def _distances_to_finish(predecessors, ready):
    # Opening the door or touching the cup still takes one action.
    distance = {state: 1 for state in ready}
    queue = deque(distance)
    while queue:
        dest = queue.popleft()
        for state in predecessors[dest]:
            if state not in distance:
                distance[state] = distance[dest] + 1
                queue.append(state)
    return distance


class DistanceLock(Lock):
    def setup(self):
        super().setup()
        if not hasattr(self, "distances"):
            self.distances = self._distances()
        self.start_distance = self.distances[self.state]

    def _distances(self):
        # Build the reachable graph including both rebound timers and rune phase.
        # All inactive runes and non-opening door actions advance like inspect.
        predecessors = defaultdict(set)
        seen = {self.state}
        queue = deque(seen)
        while queue:
            state = queue.popleft()
            phase = state[-1]
            for rune in (-1, phase, phase + 3):
                dest = self.transition(state, rune)
                predecessors[dest].add(state)
                if dest not in seen:
                    seen.add(dest)
                    queue.append(dest)

        return _distances_to_finish(predecessors, (state for state in seen if not state[0]))

    def act(self, a):
        obs = super().act(a)
        if not self.success:
            self.score = max(0, 8 * (self.start_distance - self.distances[self.state]))
        return obs


class DistanceMaze(Maze):
    def setup(self):
        super().setup()
        if not hasattr(self, "distances"):
            self.distances = self._distances()
        self.start_distance = self.distances[self._state()]

    def _state(self):
        return self.pos, frozenset(self.bag)

    def _distances(self):
        # Replay Maze.act on a scratch world to preserve portals, barriers and
        # one-way paths. Waiting and touching the cup cannot change the state.
        scratch = copy(self)
        predecessors = defaultdict(set)
        seen = {self._state()}
        queue = deque(seen)
        ready = []
        while queue:
            state = pos, bag = queue.popleft()
            cell = self.cells[pos]
            if cell == "C" and len(bag) == len(self.gems):
                ready.append(state)
            actions = ["move " + direction for direction in self.directions]
            if cell in self.gems and cell not in bag:
                actions.append("pick up " + self.gems[cell])
            for action in actions:
                scratch.pos, scratch.bag = pos, set(bag)
                scratch.finished = False
                Maze.act(scratch, action)
                if scratch.finished:
                    continue
                dest = scratch._state()
                predecessors[dest].add(state)
                if dest not in seen:
                    seen.add(dest)
                    queue.append(dest)
        return _distances_to_finish(predecessors, ready)

    def act(self, a):
        obs = super().act(a)
        if not self.finished:
            # Each pickup already shortens the route by one, so add only
            # eight more points to give twelve in total.
            progress = self.start_distance - self.distances[self._state()]
            self.score = max(0, 4 * progress + 8 * len(self.bag))
        return obs


# Minimum movement to the entrance, ignoring guards. Before pickup the trip
# also requires reaching the archive, unlocking, taking the book and returning.
_EXIT_DISTANCE = (0, 1, 2, 2, 3, 4, 5)


def _library_state(w):
    # Visited rooms affect only scoring. Keep absolute timers for patrols,
    # book chimes, equipment expiry and the single-use diversion.
    return (w.v, w.steps, w.pos, tuple(w.phases), tuple(sorted(w.used.items())),
            w.taken, w.diverted, w.unlocked)


@lru_cache(maxsize=60000)
def _can_escape(state, budget):
    v, steps, pos, phases, used, taken, diverted, unlocked = state
    distance = _EXIT_DISTANCE[pos]
    minimum = distance if taken is not None else 11 - distance + int(not unlocked)
    if budget < minimum:
        return False

    w = Library(10, "restricted-section", v, steps + budget)
    w.pos, w.taken, w.diverted, w.unlocked = pos, taken, diverted, unlocked
    w.book = taken is not None
    w.steps = steps + 1
    actions = ["move to " + w.rooms[i] for i in w.links[pos]]
    if pos == 5 and not unlocked:
        actions.insert(0, "unlock gate")
    if pos == 6 and not w.book:
        actions.insert(0, "take manuscript")
    if budget > minimum:
        # Invalid actions and exhausted equipment advance time just like wait.
        actions.append("wait")
        spent = dict(used)
        actions.extend(a for a in w.gear if a not in spent)
        if "stone" not in spent:
            actions.extend("distract " + guard for guard in w.guards)
    for action in actions:
        n = copy(w)
        n.used, n.phases = dict(used), list(phases)
        n.act(action)
        if n.success or (not n.finished and _can_escape(_library_state(n), budget - 1)):
            return True
    return False


class GuidedLibrary(Library):
    def setup(self):
        super().setup()
        self.furthest = 0
        self.closest = _EXIT_DISTANCE[6]
        self.remaining = self.shortest_escape()

    def shortest_escape(self):
        state = _library_state(self)
        for budget in range(1, self.limit - self.steps + 1):
            if _can_escape(state, budget):
                return budget
        return None

    def act(self, a):
        before = self.score
        unlocked, book, spent = self.unlocked, self.book, len(self.used)
        obs = super().act(a)
        if self.success:
            self.remaining = 0
            return obs
        if self.finished:
            self.remaining = None
            self.score = before - 20
            return obs

        # Reward each outward milestone once, even when changing corridors.
        previous = self.remaining
        self.remaining = self.shortest_escape() if previous is not None else None
        self.score = before
        if len(self.used) > spent and self.remaining is not None and self.remaining < previous:
            self.score += 2
        if not book:
            self.score += self._outward_credit()
            self.score += 10 * (self.unlocked and not unlocked) + 15 * self.book
        else:
            distance = _EXIT_DISTANCE[self.pos]
            self.score += 5 * max(0, self.closest - distance)
            self.closest = min(self.closest, distance)
        # Losing feasibility overrides this turn's gains, never future progress.
        if previous is not None and self.remaining is None:
            self.score = before - 10
        return obs

    def _outward_credit(self):
        distance = _EXIT_DISTANCE[self.pos]
        if distance <= self.furthest:
            return 0
        self.furthest = distance
        return 5 if distance <= 2 else 10
