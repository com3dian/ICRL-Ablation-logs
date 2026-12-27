"""Stateful lock, maze and timed patrol simulations."""

from typing import ClassVar

from .base import World


class Lock(World):
    colors: ClassVar = ["red", "blue", "green", "yellow", "white", "purple"]
    runes: ClassVar = ["fire", "water", "earth", "wind", "light", "shadow"]
    tables = ((28, 13, 22, 48, 45, 30), (22, 3, 14, 24, 53, 60))

    def setup(self):
        self.commands = ["activate " + x for x in self.runes] + ["inspect door", "open door"]
        self.state = (63, 0, 0, 0)
        self.goal = (
            "Extinguish all six seals and open the door. Only the two lit runes work each "
            "turn. Actions rotate the pair. Effects depend on seal states. A pulsing red "
            "seal rebounds two turns later. Open immediately when dark. " + self.view()
        )

    def transition(self, state, i):
        x, pending, due, phase = state
        y = x
        if i >= 0 and i % 3 == phase:
            y ^= self.tables[self.v][i]
            if i == 1 and x & 1:
                y ^= 32
            if i == 5 and not x & 16:
                y ^= 8
            if i == 0 and not x & 4:
                y |= 4
        y |= due
        pulse = int(x & 1 and not y & 1 and bool(y & 2))
        return y, pulse, pending, (phase + 1) % 3

    def view(self):
        x, pulse, due, phase = self.state
        on = [c for i, c in enumerate(self.colors) if x & (1 << i)]
        return (
            "Glowing seals: "
            + (", ".join(on) or "none")
            + ". Lit runes: "
            + ", ".join(self.runes[phase::3])
            + "."
            + (" Red pulses." if pulse else "")
            + (" Red sparks. Rebound next turn." if due else "")
        )

    def act(self, a):
        if a == "open door" and not self.state[0]:
            return self.end(True, "The barrier dissolves. You pass through the door.")
        i = self.runes.index(a.split()[1]) if a.startswith("activate") else -1
        self.state = self.transition(self.state, i)
        self.score = 15 * (6 - self.state[0].bit_count())
        return self.view()


class Maze(World):
    grid = ("S.RA.#.", ".##.#..", "...T.#D", ".#.#.gG", "..#.#C#", "A#..###", "BrbD...")
    directions: ClassVar = {"north": (-1, 0), "east": (0, 1), "south": (1, 0), "west": (0, -1)}
    gems: ClassVar = {"R": "red", "B": "blue", "G": "green"}

    def setup(self):
        self.goal = (
            "Take the red, blue and green gems, then touch the Cup. Silver mist portals "
            "move you instantly. Some passages are one-way. Each gem opens its matching "
            "barriers. Avoid the snare. "
        )
        self.commands = ["move " + d for d in self.directions] + [
            "pick up " + g for g in self.gems.values()
        ]
        self.commands += ["inventory", "touch cup"]
        self.cells = {
            (r, 6 - c if self.v else c): x
            for r, row in enumerate(self.grid)
            for c, x in enumerate(row)
            if x != "#"
        }
        self.pos = next(p for p, x in self.cells.items() if x == "S")
        self.blocked = {((0, 2), (0, 1)), ((6, 2), (6, 1))}
        if self.v:
            self.blocked = {((r, 6 - c), (s, 6 - d)) for (r, c), (s, d) in self.blocked}
        self.bag = set()
        self.goal += self.view()

    def exits(self):
        r, c = self.pos
        options = {}
        for direction, (dr, dc) in self.directions.items():
            dest = r + dr, c + dc
            if dest in self.cells and (self.pos, dest) not in self.blocked:
                options[direction] = dest
        return options

    def view(self):
        x = self.cells[self.pos]
        r, c = self.pos
        landmark = ("Broken lantern", "Cracked lantern", "Ivy statue", "Stone fountain")[(r * 3 + c) % 4]
        if x in self.gems and x not in self.bag:
            landmark = self.gems[x] + " gem"
        if x == "C":
            landmark = "Triwizard Cup"
        return landmark + ". Exits: " + ", ".join(self.exits()) + "."

    def act(self, a):
        prefix = ""
        if a.startswith("move"):
            dest = self.exits().get(a[5:])
            if not dest:
                return "Hedge blocks the way. " + self.view()
            x = self.cells[dest]
            if x in "rbg" and x.upper() not in self.bag:
                return self.gems[x.upper()] + " barrier."
            if x == "T":
                return self.end(False, "A snare catches you. The marshals carry you out.")
            if (dest, self.pos) in self.blocked:
                prefix = "Hedges close behind you. "
            if x in "AD":
                dest = next(p for p, cell in self.cells.items() if cell == x and p != dest)
                prefix += "Silver mist transports you. "
            self.pos = dest
        x = self.cells[self.pos]
        if x in self.gems and a == "pick up " + self.gems[x]:
            self.bag.add(x)
            self.score = 20 * len(self.bag)
        if a == "inventory" or a.startswith("pick"):
            prefix = "Bag: " + (", ".join(self.gems[k] for k in sorted(self.bag)) or "empty") + ". "
        if a == "touch cup" and x == "C":
            if len(self.bag) == 3:
                return self.end(True, "Three gems resonate. The Cup carries you to the arena.")
            return "Empty sockets lock the Cup."
        return prefix + self.view()


class Library(World):
    rooms = ("entrance", "hallway", "west", "east", "reading", "gate", "archive")
    links = ((1,), (0, 2, 3), (1, 4), (1, 4), (2, 3, 5), (4, 6), (5,))
    routes = ((1, 2, 4, 2), (3, 4, 5, 4), (5, 6, 5, 4, 3, 4))
    guards = ("filch", "cat", "ghost")
    gear: ClassVar = {"wear cloak": 4, "cast silence": 3, "mask scent": 3, "freeze time": 2}

    def setup(self):
        self.commands = ["move to " + x for x in self.rooms] + ["distract " + x for x in self.guards]
        self.commands += [*self.gear, "unlock gate", "take manuscript", "wait"]
        self.pos = 0
        self.phases = list(((0, 1, 3), (0, 2, 4))[self.v])
        self.used = {}
        self.taken = self.diverted = None
        self.book = self.unlocked = False
        self.visited = set()
        self.goal = (
            "From entrance retrieve the manuscript and return undetected. Route: entrance "
            "- hallway - (west or east) - reading - gate (unlock here) - archive. "
            "Each action advances patrols before detection at your destination. Filch sees, "
            "cat hears and smells, ghost senses magic. Gear works immediately and for "
            "cloak 4, silence 3, scent mask 3 more turns. Freeze stops two patrol ticks "
            "including this one. One stone diverts one guard for this and next turn. "
            "Each item single-use. " + self.view()
        )

    def patrol(self):
        return [route[i] for route, i in zip(self.routes, self.phases)]

    def view(self):
        nearby = [
            name + " in " + self.rooms[p]
            for name, p in zip(self.guards, self.patrol())
            if p in (*self.links[self.pos], self.pos)
        ]
        return "At " + self.rooms[self.pos] + ". Nearby: " + (", ".join(nearby) or "quiet") + "."

    def act(self, a):
        note = ""
        if a.startswith("move to "):
            dest = self.rooms.index(a[8:])
            if dest not in self.links[self.pos] or (dest == 2 and self.book):
                note = "No open passage. "
            elif dest == 6 and not self.unlocked:
                note = "Gate locked. "
            else:
                self.pos = dest
        elif a == "unlock gate" and self.pos == 5:
            self.unlocked = True
            note = "Gate unlocked. "
        elif a == "take manuscript" and self.pos == 6 and not self.book:
            self.book = True
            self.taken = self.steps
            note = "Book secured. West seals shut. Filch turns back. The book chimes every other turn. "
        elif a in self.gear and a not in self.used:
            self.used[a] = self.steps + self.gear[a] - int(a == "freeze time")
            note = a + " active. "
        elif a.startswith("distract") and "stone" not in self.used:
            self.used["stone"] = self.steps + 1
            self.diverted = a.split()[1]
            note = "The stone draws " + self.diverted + " away. "
        elif a != "wait":
            note = "No effect. "

        def active(item):
            return self.used.get(item, 0) >= self.steps

        if not active("freeze time"):
            for i, route in enumerate(self.routes):
                delta = -1 if i == 0 and self.book else 1
                self.phases[i] = (self.phases[i] + delta) % len(route)
        chime = self.book and (self.steps - self.taken) % 2 == 0 and not active("cast silence")
        if chime:
            note += "The manuscript chimes. "
        for name, p in zip(self.guards, self.patrol()):
            if active("stone") and name == self.diverted:
                continue
            if name == "cat" and chime and p in self.links[self.pos]:
                return self.end(False, note + "The cat hears the book nearby. Alarm!")
            if p != self.pos or (name == "filch" and active("wear cloak")):
                continue
            if name == "cat" and active("cast silence") and active("mask scent"):
                continue
            return self.end(False, note + name + " detects you. Alarm!")
        self.visited.add(self.pos)
        self.score = 15 * len(self.visited.intersection((4, 5, 6))) + 20 * self.book
        if self.pos == 0 and self.book:
            return self.end(True, "Outside with the manuscript. No alarm sounds.")
        return note + self.view()
