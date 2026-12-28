"""Repair, resource allocation and ritual puzzles."""

from typing import ClassVar

from .base import World


class Repair(World):
    def setup(self):
        self.goal = (
            "Repair a Time-Turner. Send a watch exactly 60 minutes into the past, return "
            "it to the present, inspect it for damage or duplicates and submit the device. "
            "Repairs invalidate previous tests. Incorrect servicing may damage components."
        )
        self.commands = [
            "inspect " + x
            for x in ("core", "hourglass", "outer ring", "inner ring", "anchor", "crystal", "watch")
        ] + [
            "read manual",
            "replace core",
            "recharge core",
            "repair hourglass",
            "rotate clockwise",
            "rotate counterclockwise",
            "reverse inner ring",
            "set anchor",
            "replace crystal",
            "activate device",
            "test device",
            "return watch",
            "submit device",
        ]
        self.power = self.glass = self.past = self.anchor = self.crystal = self.on = False
        self.tested = self.returned = self.inspected = False
        self.dial = (5, 7)[self.v]

    def act(self, a):
        if a == "read manual":
            return (
                "Replace a cracked core before glass work. Glass repair resets both rings. "
                "Dial wraps 0 to 210 by 30 minutes. Ring changes erase the anchor. "
                "Set anchor before crystal service. Restart after replacement."
            )
        if a == "submit device":
            ok = self.inspected and self.past and self.dial == 2 and self.crystal
            return self.end(
                ok,
                "A single intact watch completes the one-hour round trip."
                if ok
                else "No verified one-hour round trip.",
            )
        if a == "inspect core":
            return "Steady power." if self.power else "Core cracked and dead."
        if a == "replace core":
            self.power = self.on = True
            self.anchor = self.past = False
            obs = "Core online. Calibration erased."
        elif a == "recharge core":
            if not self.power:
                return "The cracked core will not hold a charge."
            self.on = True
            obs = "Device charged and online."
        elif not self.power:
            return "Cracked core. No power reaches the instruments."
        elif a == "inspect hourglass":
            return "Sand flows." if self.glass else "Glass cracked."
        elif a == "repair hourglass":
            self.glass = True
            self.dial = (5, 7)[self.v]
            self.past = self.anchor = False
            obs = f"Sand flows. Rings reset to future, {30 * self.dial} minutes."
        elif not self.glass:
            return "The shattered hourglass blocks calibration."
        elif a in ("rotate clockwise", "rotate counterclockwise", "reverse inner ring"):
            if a.startswith("reverse"):
                self.past = not self.past
            else:
                self.dial = (self.dial + (1 if a == "rotate clockwise" else -1)) % 8
            self.anchor = False
            obs = self.rings() + " Anchor lost."
        elif a in ("inspect inner ring", "inspect outer ring"):
            return self.rings()
        elif a == "set anchor":
            self.anchor = True
            obs = "Return anchor bound to current rings."
        elif a == "inspect anchor":
            return "Anchor locked." if self.anchor else "No return signal."
        elif a == "inspect crystal":
            return (
                "No reading without anchor."
                if not self.anchor
                else ("Clear crystal." if self.crystal else "Crystal split.")
            )
        elif a == "replace crystal":
            if not self.anchor:
                self.glass = self.crystal = False
                obs = "Unanchored surge shattered the hourglass."
            else:
                self.crystal, self.on = True, False
                obs = "Clear crystal installed. Device switched off."
        elif a == "activate device":
            self.on = True
            obs = "Device on."
        elif a == "test device" and self.on:
            self.score = 15 + 15 * self.past + 20 * (self.dial == 2)
            self.tested = True
            self.returned = self.inspected = False
            return "Watch departs. " + self.rings()
        elif a == "return watch" and self.tested:
            self.returned = self.anchor
            if not self.anchor:
                return "Watch stranded. Anchor dark."
            self.score = 35 + 15 * self.past + 20 * (self.dial == 2)
            return "Back in the present. " + self.watch()
        elif a == "inspect watch" and self.returned:
            self.inspected = True
            return self.watch()
        else:
            return "No response. Check power and test sequence."
        self.tested = self.returned = self.inspected = False
        self.score = (15 + 15 * self.past + 20 * (self.dial == 2)) if self.glass else 0
        return obs

    def rings(self):
        return f"{self.dial * 30} minutes into the " + ("past." if self.past else "future.")

    def watch(self):
        return "One intact original watch." if self.crystal else "Two identical watches!"


class Care(World):
    diets: ClassVar = {
        "hippogriff": ("meat", "dragonfly"),
        "niffler": ("berries", "apple", "mushroom"),
        "bowtruckle": ("woodlice", "dragonfly"),
        "mooncalf": ("moonflower", "berries", "mushroom"),
        "demiguise": ("apple", "berries", "woodlice"),
    }

    def setup(self):
        self.stock = {
            "meat": 2,
            "berries": 2,
            "woodlice": 2,
            "moonflower": 1,
            "apple": 1,
            "dragonfly": 1,
            "mushroom": 1,
        }
        self.goal = (
            "Feed all five creatures once each morning and evening. Advance to evening, "
            "then night for the health check. Meals cannot be undone. Start in morning. "
            "Stock: " + self.inventory()
        )
        self.dragonfly_period = "morning" if self.v else "evening"
        self.books = {
            "read diet handbook": " | ".join(x + ": " + ", ".join(y) for x, y in self.diets.items()),
            "read food safety": "Niffler needs variety and cannot mix berries with mushroom. "
            "Demiguise cannot mix apple with berries. Bowtruckle needs woodlice. Mooncalf needs moonflower.",
            "read feeding schedule": "Apple for niffler and moonflower for mooncalf only at evening. "
            "Demiguise needs woodlice in morning if used. Bowtruckle takes dragonfly only in "
            + self.dragonfly_period
            + ".",
            "read preservation guide": "Mushroom spoils at sunset. Moonflower ripens then.",
            "read behavior guide": "Hippogriff cries scare Bowtruckle into hiding until the next period. "
            "A hungry Niffler steals apples offered to others.",
        }
        self.commands = [
            *self.books,
            "inventory",
            "advance to evening",
            "advance to night",
            "isolate niffler",
        ] + [f"feed {food} to {x}" for food in self.stock for x in self.diets]
        self.meals = {x: {} for x in self.diets}
        self.period = "morning"
        self.isolated = False

    def inventory(self):
        return ", ".join(f"{k} {v}" for k, v in self.stock.items())

    def healthy(self, x):
        m = self.meals[x]
        if len(m) != 2 or not set(m.values()).issubset(self.diets[x]):
            return False
        am, pm = m["morning"], m["evening"]
        if am == "moonflower" or pm == "mushroom":
            return False
        if x == "niffler":
            return am != pm and pm == "apple"
        if x == "demiguise":
            return am == "woodlice" and pm != "woodlice"
        if x == "bowtruckle":
            return "woodlice" in (am, pm) and (
                "dragonfly" not in (am, pm) or m[self.dragonfly_period] == "dragonfly"
            )
        if x == "mooncalf":
            return pm == "moonflower"
        return True

    def act(self, a):
        if a in self.books:
            return self.books[a]
        if a == "inventory":
            return self.inventory()
        if a == "isolate niffler":
            self.isolated = True
            return "Niffler separated until the next period."
        if a == "advance to evening" and self.period == "morning":
            self.period, self.isolated = "evening", False
            return "Moonflower blooms. Any unused mushroom spoils."
        if a == "advance to night" and self.period == "evening":
            reports = []
            for x in self.meals:
                if self.healthy(x):
                    self.score += 15
                    reports.append(x + " rests comfortably, well fed.")
                else:
                    reports.append(
                        x + (" shivers and retches." if len(self.meals[x]) == 2 else " cries for food.")
                    )
            return self.end(self.score == 75, " ".join(reports))
        if a.startswith("feed "):
            _, food, _, x = a.split()
            if not self.stock[food] or self.period in self.meals[x]:
                return "No stock or already fed."
            if x == "bowtruckle" and self.period in self.meals["hippogriff"]:
                return "Bowtruckle hides from the cry."
            self.stock[food] -= 1
            if (
                food == "apple"
                and x != "niffler"
                and not self.isolated
                and self.period not in self.meals["niffler"]
            ):
                return "Niffler steals and drops the apple in the mud."
            self.meals[x][self.period] = food
            if x == "hippogriff":
                return "Hippogriff eats with a loud cry. Bowtruckle hides."
            return x + (" eats eagerly." if food in self.diets[x] else " spits out the food.")
        return "No change."


class Ritual(World):
    # Relations are evaluated on clockwise positions modulo eight.
    names = ("sun", "star", "feather", "key", "moon", "flame", "eye", "leaf")

    def setup(self):
        self.goal = (
            "Restore eight artifacts at positions 1 (north) through 8 clockwise. "
            "One tablet is corrupt: ALL its statements are false. Every other statement "
            "is true. Adjacent includes 8 and 1. Activate once to test the barrier."
        )
        self.order = (
            self.names
            if not self.v
            else ("key", "eye", "sun", "leaf", "feather", "star", "moon", "flame")
        )
        self.tablets = self.clues()
        self.slots = [None] * 8
        self.commands = ["read tablet " + x for x in self.tablets]
        self.commands += [f"place {x} at {i}" for x in self.names for i in range(1, 9)]
        self.commands += [f"swap {i} {j}" for i in range(1, 9) for j in range(i + 1, 9)]
        self.commands += ["activate circle", "inspect circle"]

    def clues(self):
        a, b, c, d, e, f, g, h = self.order
        groups = [
            [
                (f"{a} is north", lambda p: p[a] == 1),
                (f"{e} is opposite {a}", lambda p: (p[e] - p[a]) % 8 == 4),
                (f"{b} is not beside {g}", lambda p: (p[b] - p[g]) % 8 not in (1, 7)),
            ],
            [
                (f"{c} immediately follows {b} clockwise", lambda p: (p[c] - p[b]) % 8 == 1),
                (f"{g} is opposite {c}", lambda p: (p[g] - p[c]) % 8 == 4),
                (f"If {f} is even then {g} is odd", lambda p: p[f] % 2 == 1 or p[g] % 2 == 1),
            ],
            [
                (f"{d} is beside {e}", lambda p: (p[d] - p[e]) % 8 in (1, 7)),
                (f"{f} is two steps clockwise from {d}", lambda p: (p[f] - p[d]) % 8 == 2),
                (
                    f"Exactly one of {a} and {f} is beside {h}",
                    lambda p: ((p[a] - p[h]) % 8 in (1, 7)) != ((p[f] - p[h]) % 8 in (1, 7)),
                ),
            ],
            [
                (f"{h} is beside {a}", lambda p: (p[h] - p[a]) % 8 in (1, 7)),
                (
                    f"Two objects separate {b} and {e} on the shorter arc",
                    lambda p: (p[e] - p[b]) % 8 in (3, 5),
                ),
                (f"{c} is not beside {h}", lambda p: (p[c] - p[h]) % 8 not in (1, 7)),
            ],
            [
                (f"{b} is beside {f}", lambda p: (p[b] - p[f]) % 8 in (1, 7)),
                (f"{d} is opposite {g}", lambda p: (p[d] - p[g]) % 8 == 4),
                (f"{e} is even", lambda p: p[e] % 2 == 0),
            ],
        ]
        groups.insert(1 + 2 * self.v, groups.pop())
        return dict(zip("abcde", groups))

    def act(self, a):
        if a.startswith("read"):
            return ". ".join(text for text, _ in self.tablets[a[-1]]) + "."
        if a.startswith("place"):
            _, x, _, i = a.split()
            if x not in self.slots and self.slots[int(i) - 1] is None:
                self.slots[int(i) - 1] = x
        if a.startswith("swap"):
            i, j = (int(s) - 1 for s in a.split()[1:])
            self.slots[i], self.slots[j] = self.slots[j], self.slots[i]
        if a == "activate circle":
            if None in self.slots:
                return self.end(False, "Empty sockets interrupt the circle.")
            self.score = 10 * sum(x == y for x, y in zip(self.slots, self.order))
            return self.end(
                self.score == 80,
                "A continuous golden barrier surrounds the chamber."
                if self.score == 80
                else "The connections flicker. The barrier collapses.",
            )
        return "Clockwise from north: " + ", ".join(x or "_" for x in self.slots)
