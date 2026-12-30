"""Time-dependent navigation, effect scheduling and mechanical interventions."""

from functools import lru_cache

from experiments.hogwartsworld_hard10.base import World


class Stairs(World):
    # Rooms A-H. A letter repeated on a landing is a distinct staircase.
    exits = ("bca", "aca", "abd", "cae", "adf", "ega", "fha", "gag")
    periods = (3, 2, 3, 2, 3, 2, 3, 2)
    colors = ("red", "blue", "green")

    def setup(self):
        self.goal = (
            "From hall a visit eight-room Hogwarts, collect red at b, blue at d, green at f "
            "and place all three in tower h. Each command advances every rotating landing. "
            "Three stairs per room. Two- and three-beat cycles. Listen for clock cues. "
            "One local freeze, one local reversal, two reveals. " + self.start()
        )
        self.commands = [
            "inspect stairs",
            "wait",
            "freeze",
            "reverse",
            "reveal",
            "collect",
            "place seals",
            "inventory",
            "take left",
            "take middle",
            "take right",
        ]

    def start(self):
        self.state = ("a", 0, 0, 0, 0, 0, 2)
        return self.view()

    def doors(self, state):
        room, bag, t, hold, frozen, reverse, _ = state
        i = ord(room) - 97
        phase = (t - hold * (room in "ceg") - int(frozen == i + 1)) % self.periods[i]
        if (bag & 1 and room in "cde") ^ (reverse == i + 1):
            phase = -phase
        off = (phase + i + self.v * (i + 1)) % 3
        exits = self.exits[i]
        if room == "g" and not bag & 4:
            exits = exits.replace("h", "a")
        return exits[off:] + exits[:off]

    def transition(self, s, a):
        room, bag, t, hold, frozen, reverse, reveals = s
        i = ord(room) - 97
        if a.startswith("take "):
            room = self.doors(s)[["take left", "take middle", "take right"].index(a)]
        if a == "reverse" and not reverse:
            reverse = i + 1
        if a == "freeze" and not frozen:
            frozen = i + 1
        if a == "collect" and room in "bdf":
            bag |= 1 << "bdf".index(room)
        # A freeze skips one tick on the local landing. Keep that offset on later visits.
        t = (t + 1) % 6
        if bag & 2 and hold < 2:
            hold += 1
        return room, bag, t, hold, frozen, reverse, reveals - int(a == "reveal" and reveals > 0)

    def view(self):
        room, bag, t, hold, *_ = self.state
        period = self.periods[ord(room) - 97]
        clock = (t - hold * (room in "ceg") - int(self.state[4] == ord(room) - 96)) % period
        return f"Room {room}. Clock strikes {clock + 1}. Seals " + str(
            [x for i, x in enumerate(self.colors) if (1 << i) & bag]
        )

    @classmethod
    @lru_cache(maxsize=64)
    def distance(cls, start, inventory):
        # Relax the rotation clock. Every outgoing staircase is available,
        # but seals still require a collect action and green unlocks h.
        queue = [(start, inventory, 0)]
        seen = set()
        for room, bag, depth in queue:
            if (room, bag) in seen:
                continue
            seen.add((room, bag))
            if room == "h" and bag == 7:
                return depth
            if room in "bdf":
                queue.append((room, bag | (1 << "bdf".index(room)), depth + 1))
            for dest in cls.exits[ord(room) - 97]:
                if dest != "h" or bag & 4:
                    queue.append((dest, bag, depth + 1))
        raise ValueError("Unreachable tower")

    def act(self, a):
        if a == "place seals" and self.state[:2] == ("h", 7):
            return self.end(True, "Three sockets light up. Tower opens.")
        previous = self.state
        self.state = self.transition(previous, a)
        room, bag = self.state[:2]
        gain = self.distance("a", 0) - self.distance(room, bag)
        self.score = max(0, 15 * bag.bit_count() + 4 * gain)
        note = ""
        if a == "inspect stairs":
            note = "Before rotation L/M/R: " + self.doors(previous) + ". "
        if a == "reveal" and previous[-1]:
            note = "Next L/M/R: " + self.doors(self.state) + ". "
        if previous[1] != self.state[1]:
            note = {
                "b": "Red reverses c-e. ",
                "d": "Blue holds c,e,g for two ticks. ",
                "f": "Green opens the tower link. ",
            }[self.state[0]]
        return note + self.view()


class Mission(World):
    ward_drain = 2
    effects = ("gills", "invisibility", "strength", "ward", "speed", "restoration")
    delays = (1, 2, 0, 1, 0, 0)
    lengths = (8, 5, 3, 4, 3, 0)
    route = (
        "enter tunnel",
        "pass guardian",
        "cross curse",
        "lift gate",
        "take relic",
        "dash back",
        "reach shore",
    )

    def setup(self):
        self.labels = ("abcdef", "cfadbe")[self.v]
        self.goal = (
            "Retrieve the submerged relic and reach shore. Each command costs one tick. "
            "Enter tunnel breathing, pass unseen, cross protected, lift the gate, take the relic, "
            "dash back before the current catches you, then reach shore. Six single-use vials. "
            "The return current needs speed. Check the inscription for the relic's side effect."
        )
        if self.number == 21:
            self.goal += " Vials: " + ", ".join(
                x + " " + name for x, name in zip(self.labels, self.effects)
            )
        self.commands = [
            *self.route,
            "wait",
            "read inscription",
            "read notes",
            "inspect body",
            "check reflection",
            "test strength",
            "inspect aura",
        ] + ["drink " + x for x in self.labels]
        self.timers = {}
        self.used = set()
        self.stage = 0
        self.current = 0

    def covers(self, effect, delay):
        start, end = self.timers.get(effect, (0, 0))
        return start <= self.steps + delay < end

    def act(self, a):
        obs = self.apply(a)
        if self.success:
            return obs
        base = (0, 10, 23, 36, 49, 62, 76)[self.stage]
        if self.finished:
            self.score = base
            return obs
        # Reserve enough breath for the trip home, including relic drain.
        breath = max(0, self.timers.get(0, (0, 0))[1] - self.steps - 1)
        need = 7 - self.stage + (2 + self.v if self.stage <= 4 else 0)
        air = min(9, 9 * breath // need)
        ready = 0
        if self.stage <= 1:
            ready = 7 * self.covers(1, 2 - self.stage)
        elif self.stage == 2:
            ready = 7 * self.covers(3, 1)
        elif self.stage == 3:
            ready = 7 * self.covers(2, 1 + self.v) * (breath >= need)
        elif self.stage == 4 and self.v:
            ready = 7 * self.covers(2, 1) * (breath >= need)
        elif self.stage >= 5:
            ready = 7 * self.covers(4, 7 - self.stage)
        self.score = base + air + ready
        return obs

    def active(self, i):
        return self.covers(i, 0)

    def apply(self, a):
        note = ""
        if a == "read notes":
            note = (
                "Gills start next tick for eight. Invisible after two for five. Strength immediate three. "
                "Ward next tick for four. Speed immediate three. Strength costs two gill ticks. "
                "Speed extends active strength. Ward cancels concealment. Restoration extends gills "
                "by eight but strips concealment. Restoring while warded briefly drains the ward. "
            )
        if a in ("inspect body", "check reflection", "test strength", "inspect aura"):
            note = {
                "inspect body": "Gills visible. " if self.active(0) else "No gills. ",
                "check reflection": "No reflection. " if self.active(1) else "Reflection visible. ",
                "test strength": "Stone lifts. " if self.active(2) else "Stone too heavy. ",
                "inspect aura": "Ward glows. " if self.active(3) else "No ward. ",
            }[a]
        if a == "read inscription":
            note = (
                "The relic drains two ticks of breath on pickup. "
                if not self.v
                else "The relic needs active strength during pickup and drains three ticks of breath. "
            )
        if a.startswith("drink"):
            i = self.labels.index(a[-1])
            if i in self.used:
                note = "Empty vial. "
            else:
                self.used.add(i)
                start = self.steps + self.delays[i]
                self.timers[i] = [start, start + self.lengths[i]]
                note = (
                    self.effects[i]
                    + " starts "
                    + ("now" if start == self.steps else f"at tick {start}")
                    + ". "
                )
                if i in (3, 5):
                    self.timers.pop(1, None)
                if i == 2 and self.active(0):
                    self.timers[0][1] -= 2
                if i == 4 and self.active(2):
                    self.timers[2][1] += 2
                if i == 5:
                    if self.active(0):
                        self.timers[0][1] += 8
                    if self.active(3):
                        self.timers[3][1] -= self.ward_drain
        if self.stage and not self.active(0):
            return self.end(False, "Gills close underwater. Rescue team intervenes.")
        if self.stage >= 5 and self.steps - self.current > 3:
            return self.end(False, "The current sweeps the relic away.")
        if a == self.route[self.stage]:
            need = (0, 1, 3, 2, 2 if self.v else 0, 4, 4)[self.stage]
            if not self.active(need):
                return self.end(False, "Missing " + self.effects[need] + ". Expedition interrupted.")
            if self.stage == 4:
                self.current = self.steps
                self.timers[0][1] -= 2 + self.v
                note = "Relic vibration weakens gills. "
            self.stage += 1
            if self.stage == 7:
                return self.end(True, "On shore breathing normally with the intact relic.")
            note += a + " completed. "
        return (
            note
            + f"Tick {self.steps}. Active "
            + str([x for i, x in enumerate(self.effects) if self.active(i)])
            + ". Next: "
            + self.route[self.stage]
        )


class Vault(World):
    def setup(self):
        self.target = (350, 400)[self.v]
        self.goal = (
            "Use the penknife to retrieve the artifact intact and leave without alarm. "
            "Open casing, pick lock, ground the seal, balance the plate, take artifact and leave. "
            "Four weights (100,150,200,250 g) must be shared between clamp and counterweight. "
            "Tools: knife, rubber, crystal, wire, wood, glass, resin and weights. "
            "Knife takes two fittings. Read notes and inspect the scale."
        )
        self.commands = [
            "read notes",
            "inspect scale",
            "inspect vault",
            "wrap knife",
            "attach crystal",
            "attach wire to knife",
            "attach wire to wood",
            "brace with glass",
            "apply resin",
            "open casing",
            "release catch",
            "pick lock",
            "ground seal",
            "take artifact",
            "leave",
        ]
        self.commands += [f"{op} {n}" for op in ("clamp", "place") for n in (100, 150, 200, 250)]
        self.tool = []
        self.weights = {}
        self.stage = 0
        self.catch = False
        self.resin = self.stick = self.braced = self.alarm = False
        self.deadline = None

    def balanced(self):
        return abs(sum(n for n, op in self.weights.items() if op == "place") - self.target) <= 10

    def act(self, a):
        if self.deadline is not None and self.steps > self.deadline and not self.braced:
            return self.end(False, "Delayed spring release shatters the artifact.")
        if a == "read notes":
            return (
                "Release the catch inside before picking. Insulate the knife before fitting the crystal. A live wire on the blade triggers a trap. "
                "Ground via wire on wood. Secure the spring within two actions of picking the lock, "
                "using glass then resin or a 100g or 150g clamp. Touching the plate before grounding trips it. "
                "Replace the load within 10g before removal."
            )
        if a == "inspect scale":
            return f"Plate reads {self.target}g."
        if a == "wrap knife" and "rubber" not in self.tool and len(self.tool) < 2:
            self.tool.append("rubber")
        elif a == "attach crystal" and "crystal" not in self.tool and len(self.tool) < 2:
            self.tool.append("crystal")
        elif (
            a == "attach wire to knife"
            and not self.stick
            and "wire" not in self.tool
            and len(self.tool) < 2
        ):
            self.tool.append("wire")
        elif a == "attach wire to wood" and "wire" not in self.tool:
            self.stick = True
        elif a == "open casing" and self.stage == 0:
            if not self.tool or self.tool[0] != "rubber":
                return self.end(False, "Bare metal trips the outer alarm.")
            self.stage = 1
        elif a == "release catch" and self.stage == 1:
            self.catch = True
            return "Catch released."
        elif a == "pick lock" and self.stage == 1 and self.catch:
            if self.tool != ["rubber", "crystal"]:
                return self.end(False, "Blade melts or shorts the alarm.")
            self.deadline = self.steps + 2
            self.stage = 2
        elif a == "brace with glass" and self.stage == 2:
            self.resin = True
        elif a == "apply resin" and self.resin:
            self.braced = True
        elif a.startswith(("clamp ", "place ")):
            op, n = a.split()
            n = int(n)
            if n not in self.weights:
                if op == "place" and self.stage != 3:
                    return self.end(False, "Plate alarm!")
                self.weights[n] = op
                if op == "clamp" and self.stage == 2 and n in (100, 150):
                    self.braced = True
        elif a == "ground seal" and self.stage == 2:
            if not (self.braced and self.stick):
                return self.end(False, "Arc or spring destroys the artifact.")
            self.stage = 3
        elif a == "take artifact" and self.stage == 3:
            self.alarm = not self.balanced()
            self.stage = 4
        elif a == "leave" and self.stage == 4:
            return self.end(
                not self.alarm,
                "Alarm rings." if self.alarm else "Outside. Artifact intact, plate level, no alarm.",
            )
        self.score = (0, 10, 25, 45, 60)[self.stage] + 15 * (self.stage >= 3 and self.balanced())
        return (
            f"Knife fittings {self.tool}. Grounding rod {self.stick}. Layers cleared {self.stage}. "
            f"Spring secured {self.braced}. Weights {self.weights}. "
            + (
                "Plate rising."
                if self.alarm
                else "Plate level."
                if self.balanced()
                else "Load unmatched."
            )
        )
