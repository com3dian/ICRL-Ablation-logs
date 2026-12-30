"""An energy network and a stateful optical bench."""

from itertools import product

from experiments.hogwartsworld_hard10.base import World


class Network(World):
    def setup(self):
        self.rooms = ("abcdefgh", "ehgacdbf")[self.v]
        self.levels = dict(zip(self.rooms, (10, 1, 1, 10, 1, 1, 10, 1)))
        self.commands = ["scan", "test stability", "inspect tank"]
        self.commands += [
            f"{op} {amount} {x}"
            for x in self.rooms
            for amount in (10, 20, 30)
            for op in ("absorb", "release")
        ]
        self.commands += [
            f"{op} {x}" for op in ("inspect", "isolate", "stabilize", "repair") for x in self.rooms
        ]
        self.clock = self.tank = self.full = 0
        self.fuses = set()
        self.streak = dict.fromkeys(self.rooms, 0)
        self.offline = dict.fromkeys(self.rooms, 0)
        self.used = {}
        self.scans = 2
        self.goal = (
            "Redistribute light in eight rooms. "
            + ", ".join(sorted(self.rooms[::3]))
            + " need 40-50 units each, all others exactly 40. Leave the 50-unit tank empty and "
            "pass three more hours of stability. Transfers are in tens. Four hidden shared lines. "
            "Persistent overload blows fuses, blackout can cause emergency draws or losses, "
            "and a full tank leaks. Two scans. Isolate a line or stabilize a room for three ticks, "
            "or repair one fuse, each once. Every command costs a tick. " + self.readout()
        )

    def readout(self):
        return (
            "Rooms "
            + str({x: 10 * self.levels[x] for x in sorted(self.rooms)})
            + f". Tank {10 * self.tank}. Broken {sorted(self.fuses)}."
        )

    def normal(self, x):
        return self.levels[x] in ((4, 5) if x in self.rooms[::3] else (4,)) and x not in self.fuses

    def protected(self, op, x):
        target, end = self.used.get(op, (None, 0))
        return x == target and self.clock <= end

    def tick(self):
        notes = []
        self.full = self.full + 1 if self.tank == 5 else 0
        if self.full >= 2:
            self.tank -= 1
            notes.append("Tank leaked ten.")
        for x in self.rooms:
            self.streak[x] = self.streak[x] + 1 if self.levels[x] > 8 else 0
            self.offline[x] = self.offline[x] + 1 if not self.levels[x] else 0
            if self.streak[x] >= 10 and not self.protected("stabilize", x):
                self.fuses.add(x)
                notes.append(x + " fuse blown.")
            if self.offline[x] == 2 and not self.protected("isolate", x):
                src = max(self.rooms, key=self.levels.get)
                if self.levels[src] > 0:
                    self.levels[src] -= 1
                    if x == self.rooms[5]:
                        notes.append("Greenhouse backup consumes ten from " + src + ".")
                    else:
                        self.levels[x] += 1
                        notes.append(f"Emergency draw {src} to {x}.")
        return " ".join(notes)

    def transfer(self, op, units, x):
        if x in self.fuses:
            return "Fuse broken."
        if op == "absorb":
            if self.levels[x] < units or self.tank + units > 5:
                return "Insufficient energy or tank space."
            self.tank += units
            self.levels[x] -= units
        else:
            if self.tank < units:
                return "Empty tank or insufficient energy."
            self.tank -= units
            self.levels[x] += units
            i = self.rooms.index(x)
            lines = {1: 2, 4: 5, 2: 7, 5: 1}
            if i in lines and not self.protected("isolate", x):
                dest = self.rooms[lines[i]]
                if (i in (1, 4) and units == 3) or (i in (2, 5) and self.levels[x] > 4):
                    self.levels[x] -= 1
                    self.levels[dest] += 1
                    return f"A ten-unit pulse travels from {x} to {dest}."
        return f"{x} now {10 * self.levels[x]}. Tank {10 * self.tank}."

    def act(self, a):
        self.clock = self.steps
        msg = ""
        if a.startswith(("absorb ", "release ")):
            op, n, x = a.split()
            msg = self.transfer(op, int(n) // 10, x)
        elif a.startswith(("isolate ", "repair ", "stabilize ")):
            op, x = a.split()
            if op not in self.used:
                self.used[op] = (x, self.clock + 2)
                if op == "repair":
                    self.fuses.discard(x)
                    self.streak[x] = 0
                msg = f"{op} applied to {x}."
            else:
                msg = "Tool spent."
        msg += " " + self.tick()
        if a == "scan" and self.scans:
            self.scans -= 1
            msg += self.readout()
        if a == "inspect tank":
            msg += f" Tank {10 * self.tank}."
        elif a.startswith("inspect "):
            msg += f" Room {a[-1]} reads {10 * self.levels[a[-1]]}."
        if a == "test stability":
            stable = all(self.normal(x) for x in self.rooms) and not self.tank
            for _ in range(3):
                self.clock += 1
                msg += " " + self.tick()
                stable &= all(self.normal(x) for x in self.rooms)
        count = sum(self.normal(x) for x in self.rooms)
        self.score = 8 * count + 12 * (count == 8) + 12 * (count == 8 and not self.tank)
        if a == "test stability":
            return self.end(
                stable,
                msg
                + self.readout()
                + (" All stable for three hours." if stable else " Network unstable."),
            )
        return msg.strip() or "Clock advances."


class Machine(World):
    settings = (
        ("1", "2", "3", "4", "5"),
        ("red", "blue", "green", "white"),
        ("cw", "ccw"),
        ("sun", "moon", "star", "earth"),
    )
    controls = ("energy", "crystal", "rotate", "rune")
    # Target windows: inclusive light range, maximum temperature, exact frequency.
    targets = ((38, 43, 75, 120), (51, 56, 85, 180), (21, 26, 50, 90))

    def setup(self):
        self.goal = (
            "Discover the black box. Produce three signatures in order without resetting. "
            "Targets (inclusive light range, maximum temperature, exact frequency): "
            + str(self.targets)
            + ". Set all four controls before first activation. Settings persist. "
            "Heat, residue and charge persist. Wrong outputs do not advance the stage."
        )
        self.commands = [
            op + " " + x for op, opts in zip(self.controls, self.settings) for x in opts
        ] + ["activate", "cool", "purge", "inspect"]
        self.dials = [None] * 4
        self.memory = (0, -1, 0, -1)
        self.stage = 0

    @staticmethod
    def fire(v, dials, memory):
        e, c, d, r = dials
        e += 1
        c = (c + v) % 4
        d ^= v
        r = (r + v) % 4
        heat, prev, charge, last_dir = memory
        residue = prev == c and d == last_dir
        light = e * (10, 8, 12, 7)[c] + (0, 6, 3, 9)[r] + 6 * (c == r) + charge - 6 * residue
        temp = 20 + 8 * e + heat + 6 * residue + 8 * (e >= 4 and d == 1)
        freq = 60 + 30 * ((r + 2 * d + c) % 5)
        new = (max(0, temp - 32), c, 8 if r == 3 else 0, d)
        return (light, temp, freq), new

    def matches(self, stage, output):
        lo, hi, maximum, f = self.targets[stage]
        light, temp, freq = output
        return lo <= light <= hi and temp <= maximum and freq == f

    def alignment(self, dials):
        # Discard simulated heat, charge and residue until a real activation.
        (light, temp, freq), _ = self.fire(self.v, dials, self.memory)
        lo, hi, maximum, f = self.targets[self.stage]
        gap = max(lo - light, light - hi, 0)
        return max(0, 9 - gap) + max(0, 8 - abs(f - freq) // 10) + max(0, 5 - max(0, temp - maximum))

    def act(self, a):
        obs = self.apply(a)
        if not self.success and any(x is not None for x in self.dials):
            options = [
                range(len(opts)) if x is None else (x,) for x, opts in zip(self.dials, self.settings)
            ]
            values = [self.alignment(d) for d in product(*options)]
            credit = sum(values) * (4 - self.dials.count(None)) // (4 * len(values))
            self.score = 30 * self.stage + credit
        return obs

    def apply(self, a):
        if a == "activate":
            if None in self.dials:
                return "Four controls required."
            result, self.memory = self.fire(self.v, self.dials, self.memory)
            if self.matches(self.stage, result):
                self.stage += 1
            obs = f"Light {result[0]}, temperature {result[1]}, frequency {result[2]}. Signatures {self.stage}/3."
            if self.stage == 3:
                return self.end(True, obs + " Chamber opens.")
            return obs
        if a == "cool":
            self.memory = (0, *self.memory[1:])
        elif a == "purge":
            self.memory = (self.memory[0], -1, 0, -1)
        elif a == "inspect":
            return f"Heat {self.memory[0]}, last crystal residue {self.memory[1] >= 0}, stored charge {self.memory[2]}."
        elif a:
            op, x = a.split()
            i = self.controls.index(op)
            self.dials[i] = self.settings[i].index(x)
        return "Controls: " + str(
            [self.settings[i][x] if x is not None else "unset" for i, x in enumerate(self.dials)]
        )
