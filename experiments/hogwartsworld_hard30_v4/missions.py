from copy import copy
from functools import lru_cache

from experiments.hogwartsworld_hard10.base import World
from experiments.hogwartsworld_hard30 import missions as v3


class Stairs(v3.Stairs):
    def setup(self):
        super().setup()
        self.goal = (
            "From a collect red at b, blue at d and green at f, then place seals at h. "
            "Each departure advances that room's local clock only. Inspect shows left, reveal shows all three now. "
            "One freeze skips a departure tick, one reversal, two reveals. " + self.view()
        )

    def start(self):
        self.room = "a"
        self.bag = 0
        self.ticks = dict.fromkeys("abcdefgh", 0)
        self.frozen = self.reversed = None
        self.reveals = 2
        return self.view()

    def view(self):
        return f"Room {self.room}. Local clock {self.ticks[self.room] + 1}. Seals " + str(
            [x for i, x in enumerate(self.colors) if self.bag & (1 << i)]
        )

    def doors(self):
        i = ord(self.room) - 97
        phase = self.ticks[self.room]
        if (self.room == "c" and bool(self.bag & 1)) ^ (self.reversed == self.room):
            phase = -phase
        off = (phase + i + self.v * (i + 1)) % 3
        exits = self.exits[i]
        if self.room == "g" and not self.bag & 4:
            exits = exits.replace("h", "a")
        return exits[off:] + exits[:off]

    def act(self, a):
        x = self.room
        note = ""
        if a.startswith("take "):
            self.room = self.doors()[["take left", "take middle", "take right"].index(a)]
            if self.frozen == x:
                self.frozen = "spent"
            elif not (x == "e" and self.bag & 2):
                self.ticks[x] = (self.ticks[x] + 1) % self.periods[ord(x) - 97]
        elif a == "freeze" and self.frozen is None:
            self.frozen = x
        elif a == "reverse" and self.reversed is None:
            self.reversed = x
        elif a == "collect" and x in "bdf":
            self.bag |= 1 << "bdf".index(x)
            note = {
                "b": "Red reverses c. ",
                "d": "Blue fixes e. ",
                "f": "Green opens the tower link. ",
            }[x]
        elif a == "inspect stairs":
            note = f"Left: {self.doors()[0]}. "
        elif a == "reveal":
            note = "No reveals left. "
            if self.reveals:
                self.reveals -= 1
                note = f"L/M/R: {self.doors()}. "
        elif a == "place seals" and x == "h" and self.bag == 7:
            return self.end(True, "Tower opens.")
        self.score = max(
            0,
            6 * (self.distance("a", 0) - self.distance(self.room, self.bag)) + 8 * self.bag.bit_count(),
        )
        return note + self.view()


class Mission(v3.Mission):
    lengths = (9, 5, 4, 4, 4, 0)
    ward_drain = 0

    def setup(self):
        super().setup()
        self.prepared = {}

    def transition(self, a):
        obs = super().apply(a)
        if a == "read notes" and not self.finished:
            return (
                "Gills start next tick for nine. Invisible after two for five. Strength immediate four. "
                "Ward next tick for four. Speed immediate four. Strength costs two active gill ticks. "
                "Speed extends active strength. Ward and restoration cancel concealment. "
                "Restoration extends active gills by eight. " + obs[obs.index("Tick ") :]
            )
        return obs

    def can_finish(self, budget):
        return attainable(self.v, self.stage, self.steps, self.current, self.timer_key(), budget)

    def timer_key(self):
        # Distinguish cancelled concealment from an unused vial.
        return tuple(tuple(self.timers.get(i, (0, 0) if i in self.used else ())) for i in range(6))

    def act(self, a):
        before = self.used.copy()
        obs = self.transition(a)
        if self.success:
            return obs
        viable = not self.finished and self.can_finish(self.limit - self.steps)
        for i in self.used - before:
            self.prepared[i] = (
                10 if viable and self.can_finish(self.limit - self.steps - 1) else 5 if viable else 0
            )
        # A successful phase banks its preparation. Expired unused effects lose credit.
        deadlines = (7, 2, 5 if self.v else 4, 3, 7, 7)
        for i in self.prepared:
            if self.stage < deadlines[i] and i != 5 and self.timers.get(i, (0, 0))[1] <= self.steps + 1:
                self.prepared[i] = 0
        self.score = max(0, 5 * self.stage + sum(self.prepared.values()) - 10 * (not viable))
        return obs


class NamedMission(Mission):
    """Reward completed legs. Charge failure once, including budget exhaustion."""

    milestones = (0, 10, 25, 40, 55, 70, 85, 100)

    def act(self, a):
        obs = self.transition(a)
        self.score = self.milestones[self.stage]
        # World.step marks timeouts after act returns.
        if not self.success and (self.finished or self.steps >= self.limit):
            self.score = max(0, self.score - 20)
        return obs


class NamedMissionV42(Mission):
    # Cumulative credit for completed legs. Vial bonuses follow effect IDs,
    # independent of the variation's vial labels and the chosen route.
    milestones = (0, 5, 10, 15, 25, 35, 40)
    bonuses = dict(gills=3, invisibility=3, strength=15, ward=3, speed=3, restoration=20)

    def setup(self):
        super().setup()
        self.viable = True

    def act(self, a):
        previous_stage = self.stage
        obs = self.transition(a)
        if self.success or not self.viable:
            return obs
        self.viable = not self.finished and self.can_finish(self.limit - self.steps)
        if self.viable:
            self.score = self.milestones[self.stage] + sum(self.bonuses[self.effects[i]] for i in self.used)
        else:
            # A leg that exhausts the remaining budget cannot earn a bonus.
            self.score = self.milestones[previous_stage]
        return obs


@lru_cache(maxsize=60000)
def attainable(v, stage, step, current, timers, budget):
    """Simulate only progress, unused vials and waits. Other actions are waits."""
    if stage == 7:
        return True
    if budget < 7 - stage + sum(not t for t in timers):
        return False
    s = Mission(22, "potion-mission-blind", v, step + budget)
    s.stage, s.current, s.steps = stage, current, step + 1
    choices = [s.route[stage]] + ["drink " + s.labels[i] for i, t in enumerate(timers) if not t]
    if any(t and t[0] > step + 1 for t in timers):
        choices.append("wait")
    for a in choices:
        n = copy(s)
        n.used = {i for i, t in enumerate(timers) if t}
        n.timers = {i: list(t) for i, t in enumerate(timers) if t}
        n.finished = n.success = False
        n.transition(a)
        if n.success:
            return True
        if n.finished:
            continue
        if attainable(v, n.stage, step + 1, n.current, n.timer_key(), budget - 1):
            return True
    return False


class Vault(World):
    materials = ("rubber", "crystal", "copper", "silver", "obsidian")
    rods = ("wire wood", "wire glass", "silver wood", "crystal glass")

    def setup(self):
        self.goal = (
            "Use the penknife to open the casing, release the catch, pick the lock, secure the spring, "
            "ground the seal, balance the plate, take the artifact and leave. "
            "Two distinct ordered fittings and one grounding rod. Weights 100,150,200,250,300g are shared. "
            "Inspect knife, seal, spring or scale for clues."
        )
        self.commands = [
            "read notes",
            "inspect knife",
            "inspect seal",
            "inspect scale",
            "inspect spring",
            "open casing",
            "release catch",
            "pick lock",
            "ground seal",
            "take artifact",
            "leave",
        ]
        self.commands += ["fit " + x for x in self.materials] + ["assemble " + x for x in self.rods]
        self.commands += [f"{op} {n}" for op in ("place", "clamp") for n in range(100, 301, 50)]
        self.key = (("rubber", "crystal"), ("silver", "obsidian"))[self.v]
        self.rod_key = self.rods[3 * self.v]
        self.target = (450, 400)[self.v]
        self.low = 100 + 100 * self.v
        self.tool = []
        self.rod = None
        self.stage = 0
        self.catch = False
        self.clamp = None
        self.placed = set()
        self.deadline = None

    def act(self, a):
        obs = self.apply(a)
        if not self.success:
            self.score = (
                8 * sum(x == y for x, y in zip(self.tool, self.key))
                + 8 * (self.stage >= 1)
                + 6 * self.catch
                + 10
                * (
                    (self.stage >= 2)
                    + bool(self.clamp)
                    + (self.rod == self.rod_key)
                    + (self.stage >= 3)
                    + (sum(self.placed) == self.target)
                    + (self.stage >= 4)
                )
            )
        return obs

    def apply(self, a):
        if self.deadline and not self.clamp and self.steps > self.deadline:
            return self.end(False, "Delayed spring release shatters the artifact.")
        return self._apply_action(a)

    def _apply_action(self, a):
        if a == "read notes":
            return "Secure the spring within two actions after picking. Ground before touching the plate. Replace its exact load."
        if a == "inspect knife":
            if not self.tool:
                return "Two empty slots."
            return (
                "Steady resonance."
                if tuple(self.tool) == self.key[: len(self.tool)]
                else "Uneven resonance."
            )
        if a == "inspect seal":
            return "Current dissipates." if self.rod == self.rod_key else "Static persists."
        if a == "inspect spring":
            return f"Clamp range {self.low}-{self.low + 50}g."
        if a == "inspect scale":
            return f"Plate reads {self.target}g."
        if a.startswith("fit ") and len(self.tool) < 2 and a[4:] not in self.tool:
            self.tool.append(a[4:])
            return "Fitting clicks into place."
        if a.startswith("assemble ") and self.rod is None:
            self.rod = a[9:]
            return "Rod assembled."
        if a == "open casing" and not self.stage:
            if self.tool[:1] != [self.key[0]]:
                return self.end(False, "Outer alarm.")
            self.stage = 1
        elif a == "release catch" and self.stage == 1:
            self.catch = True
        elif a == "pick lock" and self.stage == 1 and self.catch:
            if tuple(self.tool) != self.key:
                return self.end(False, "Blade melts.")
            self.stage = 2
            self.deadline = self.steps + 2
        elif a.startswith("clamp ") and self.stage == 2 and not self.clamp:
            n = int(a.split()[1])
            if not self.low <= n <= self.low + 50:
                return self.end(False, "Spring snaps.")
            self.clamp = n
        elif a == "ground seal" and self.stage == 2:
            if not self.clamp or self.rod != self.rod_key:
                return self.end(False, "Arc destroys artifact.")
            self.stage = 3
        elif a.startswith("place "):
            if self.stage != 3:
                return self.end(False, "Plate alarm.")
            n = int(a.split()[1])
            if n != self.clamp:
                self.placed.add(n)
        elif a == "take artifact" and self.stage == 3:
            if sum(self.placed) != self.target:
                return self.end(False, "Load alarm.")
            self.stage = 4
        elif a == "leave" and self.stage == 4:
            return self.end(True, "Outside with artifact.")
        else:
            return "No change."
        return f"Stage {self.stage}. Catch released {self.catch}. Clamp {self.clamp}. Plate weights {sorted(self.placed)}."


class ReversibleVault(Vault):
    def setup(self):
        super().setup()
        self.commands.extend(["remove fitting 1", "remove fitting 2"])
        self.tool = [None, None]
        self.slot_credit = [0, 0]
        self.tried = set()
        self.full_penalty = 0

    def restore_history(self, history):
        # Reconstruct only actual installations from committed attempts.
        # The runner separately replays the unfinished attempt after reset.
        replay = copy(self)
        for attempt in history:
            replay.reset()
            for step in attempt["steps"]:
                replay.step(step["action"])
            self.tried.update(replay.tried)

    def _apply_action(self, a):
        if a.startswith("remove fitting "):
            slot = int(a[-1]) - 1
            if self.tool[slot] is None:
                return "Slot already empty."
            self.tool[slot] = None
            self.slot_credit[slot] = 0
            return "Fitting removed."
        if a.startswith("fit "):
            if None not in self.tool:
                self.full_penalty += 3
                return "No change."
            material = a[4:]
            if material in self.tool:
                return "No change."
            slot = self.tool.index(None)
            self.tool[slot] = material
            pair = (slot, material)
            base = 15 if material == self.key[slot] else -10
            self.slot_credit[slot] = base + 3 * (pair not in self.tried)
            self.tried.add(pair)
            return "Fitting clicks into place."
        if a == "inspect knife":
            if not any(self.tool):
                return "Two empty slots."
            if all(x is None or x == y for x, y in zip(self.tool, self.key)):
                return "Steady resonance."
            return "Uneven resonance."
        return super()._apply_action(a)

    def act(self, a):
        obs = self.apply(a)
        if not self.success:
            self.score = (
                sum(self.slot_credit) - self.full_penalty
                + 10 * (self.stage >= 1)
                + 5 * self.catch
                + 10 * (self.stage >= 2)
                + 10 * bool(self.clamp)
                + 10 * (self.stage >= 3)
                + 10 * (sum(self.placed) == self.target)
                + 5 * (self.stage >= 4)
                - 20 * (self.finished and obs.endswith("alarm."))
            )
        return obs
