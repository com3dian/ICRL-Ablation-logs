"""Deterministic design and allocation experiments."""

from itertools import pairwise, product

from experiments.hogwartsworld_hard10.base import World


class Wands(World):
    woods = ("holly", "ash", "yew", "willow", "maple", "oak")
    cores = ("phoenix", "unicorn", "phoenix", "unicorn", "dragon", "dragon")
    flex = ("flexible", "rigid", "rigid", "flexible", "flexible", "rigid")
    style = ("defense", "healing", "attack", "healing", "attack", "defense")
    # Acceptable wood profiles. Earlier probes each admit extra candidates.
    fits = ("abc", "adf", "be", "cf", "de", "ab")

    def setup(self):
        self.labels = ("abcdef", "cfdaeb")[self.v]
        self.goal = (
            "Assign one wand a-f per pupil 1-6, test each for stable casting and form a group "
            "shield. Warm grip and initial sparks can mislead. Sparks partially bind a wand. "
            "Release any bond to reassign it. Check adjacent pairs before casting the group shield."
        )
        if self.number == 16:
            self.goal += " Pupils: Rowan, Hazel, Felix, Iris, Bram, Nora. Wands: " + ", ".join(
                f"{x} {self.woods[i]} with {self.cores[i]}" for i, x in enumerate(self.labels)
            )
        self.commands = (
            ["read resonance", "group spell"]
            + [f"{op} {n}" for n in "123456" for op in ("test", "spark", "release")]
            + [f"give {x} to {n}" for n in "123456" for x in self.labels]
        )
        self.commands += ["inspect " + x for x in self.labels]
        self.held = {}
        self.partial = set()
        self.stable = set()

    def profile(self, x):
        return "abcdef"[self.labels.index(x)]

    def compatible(self, n, x):
        return self.profile(x) in self.fits[n - 1]

    def clash(self, x, y):
        j, k = self.labels.index(x), self.labels.index(y)
        return self.cores[j] == self.cores[k] == "phoenix" or self.style[j] == self.style[k] == "attack"

    def interference(self, order):
        return [
            f"{i}/{i + 1}" for i, (x, y) in enumerate(pairwise(order), 1) if x and y and self.clash(x, y)
        ]

    def has_option(self, n, matched):
        free = set(self.labels) - set(matched.values())
        neighbors = [matched[i] for i in (n - 1, n + 1) if i in matched]
        return any(self.compatible(n, x) and not any(self.clash(x, y) for y in neighbors) for x in free)

    def act(self, a):
        obs = self.apply(a)
        if self.success:
            return obs
        # A local fit is less useful if it strands a remaining pupil.
        matched = {n: x for n, x in self.held.items() if self.compatible(n, x)}
        stranded = sum(not self.has_option(n, matched) for n in range(1, 7) if n not in matched)
        conflicts = self.interference([matched.get(n) for n in range(1, 7)])
        self.score = max(0, 9 * len(matched) + 5 * len(self.stable) - 14 * (len(conflicts) + stranded))
        return obs

    def apply(self, a):
        if a == "read resonance":
            return "Pupils stand in a line. Adjacent phoenix cores or two adjacent attack wands collide."
        if a.startswith("inspect"):
            i = self.labels.index(a[-1])
            return f"{self.flex[i]} {self.style[i]}, {self.cores[i]} core."
        if a == "group spell":
            if len(self.stable) != 6:
                return "Some pupils lack verified stable beams."
            pairs = self.interference([self.held[n] for n in range(1, 7)])
            return self.end(
                not pairs,
                "A single steady shield forms." if not pairs else "Collisions: " + ", ".join(pairs),
            )
        if not a:
            return "No change."
        n = int(a[-1])
        if n in self.stable and not a.startswith("release"):
            return "Fully bonded. Beam stable."
        if a.startswith("release"):
            self.stable.discard(n)
            self.partial.discard(n)
            self.held.pop(n, None)
            return "Hand free."
        if a.startswith("give"):
            x = a.split()[1]
            if n in self.partial or x in self.held.values():
                return "Release the old grip first."
            self.held[n] = x
            return (
                "Warm grip."
                if self.compatible(n, x) or self.flex[self.labels.index(x)] == "flexible"
                else "Cold grip."
            )
        if n not in self.held:
            return "Empty hand."
        x = self.held[n]
        if self.compatible(n, x) or self.cores[self.labels.index(x)] != "unicorn":
            self.partial.add(n)
            if a.startswith("spark"):
                return "Bright sparks. A thread binds the grip."
            if self.compatible(n, x):
                self.stable.add(n)
                return "Sparks settle into a steady beam. Bond sealed."
            return "Bright sparks, then violent flickering. A thread remains."
        return "No sparks."


class Phoenix(World):
    food = ("berries", "nectar", "seeds")
    home = ("volcano", "forest", "peak")
    charm = ("vitality", "ward", "rebirth")

    def setup(self):
        self.goal = (
            "Complete three phoenix lives totalling at least 300 years with three rebirths. "
            "Select a food, home and charm anew before each advance. Ash vitality carries to "
            "the next life. Examine ashes or feathers to investigate delayed effects."
        )
        self.commands = ["advance", "inspect feathers", "inspect ashes", "read notes"] + [
            op + " " + x
            for op, opts in zip(("feed", "home", "cast"), (self.food, self.home, self.charm))
            for x in opts
        ]
        self.choices = {}
        self.ages = []
        self.vitality = 0

    @staticmethod
    def cycle(v, choice, vit):
        f, h, c = choice
        # The two aviaries have different climates and food batches.
        f = (f + v) % 3
        h = (h + 2 * v) % 3
        base = ((92, 76, 80), (63, 88, 74), (58, 69, 67))[f][h]
        age = base - 16 + (30, 6, 0)[c] + vit + 14 * (vit >= 25 and c == 0)
        if f == h == c == 0:
            age += 19
        boost = (0, 5, 21)[f] + (0, 4, -3)[h] + (-34, 0, 20)[c]
        if f == h == 0:
            boost -= 20
        return age, max(-40, min(48, boost + vit // 3))

    def act(self, a):
        obs = self.apply(a)
        if not self.success:
            # Price ash only while a successor can use it. Preview the selected
            # life without committing years or mutating the next generation.
            total = sum(self.ages)
            carry = self.vitality if len(self.ages) < 3 else 0
            if self.choices:
                choices = [
                    (self.choices[k],) if k in self.choices else range(3)
                    for k in ("feed", "home", "cast")
                ]
                returns = [
                    years + (ash if len(self.ages) < 2 else 0)
                    for years, ash in (self.cycle(self.v, c, carry) for c in product(*choices))
                ]
                # Average unresolved choices rather than assuming optimal play.
                total += carry + (sum(returns) // len(returns) - carry) * len(self.choices) // 4
            else:
                total += carry
            self.score = max(0, min(89, total * 3 // 10))
        return obs

    def selection(self):
        return tuple(self.choices[k] for k in ("feed", "home", "cast"))

    def apply(self, a):
        if a == "read notes":
            return (
                "Vitality charms prolong this life but leave poor ashes. Rebirth charms strengthen successors. "
                "Certain foods store energy especially well. Habitat changes how each food burns."
            )
        if a.startswith("inspect"):
            return "Ashes and feathers: " + (
                "radiant"
                if self.vitality >= 30
                else "healthy"
                if self.vitality >= 0
                else "pale and cracked"
            )
        if a == "advance":
            if len(self.choices) != 3:
                return "Choose all three settings first."
            choice = self.selection()
            years, self.vitality = self.cycle(self.v, choice, self.vitality)
            self.choices.clear()
            self.ages.append(years)
            obs = f"Phoenix reborn after {years} years. Lives {self.ages}. " + self.act("inspect ashes")
            if len(self.ages) == 3:
                return self.end(sum(self.ages) >= 300, obs + f" Total {sum(self.ages)} years.")
            return obs
        if a:
            op, x = a.split()
            self.choices[op] = {"feed": self.food, "home": self.home, "cast": self.charm}[op].index(x)
        return "Current selections " + str(self.choices)


class Broom(World):
    components = (
        ("ash", "willow", "oak", "maple"),
        ("birch", "hazel", "pine", "reed"),
        ("ember", "wind", "storm", "lunar"),
        ("brass", "silver", "steel"),
        ("amber", "jade", "quartz"),
    )
    charms = ("speed", "stability", "lift", "steering", "efficiency")
    tests = ("speed", "turn", "endurance", "load", "structure")

    def setup(self):
        self.goal = (
            "Assemble shaft, bristles, core, ring and steering crystal. Add up to two distinct charms. "
            "Complete the course with speed >=100 km/h, turning radius <=5 m, endurance >=30 min, "
            "payload >=80 kg and no damage. Tests stress the frame. Replacing the shaft repairs "
            "it. You can revise a failed design and retry within the time limit."
        )
        self.commands = ["read manual", "full course", "clear charms"] + [
            "test " + x for x in self.tests
        ]
        self.commands += ["inspect " + x for options in self.components for x in options]
        self.commands += ["install " + x for options in self.components for x in options] + [
            "cast " + x for x in self.charms
        ]
        self.parts = {}
        self.mods = set()
        self.wear = 0

    @staticmethod
    def attributes(v, component, index):
        options = (
            ((4, 8, 4), (3, 5, 9), (7, 10, 2), (5, 7, 6)),
            ((6, 3, 7), (8, 2, 4), (5, 5, 9), (9, 1, 3)),
            ((9, 37), (6, 46), (12, 32), (8, 42)),
            ((0, 0), (3, 2), (6, 4)),
            (1, 3, 2),
        )[component]
        return options[(index + (v if component in (2, 4) else 0)) % len(options)]

    @classmethod
    def performance(cls, v, parts, mods):
        shaft, tail, core, ring, steer = parts
        mass, strength, flex = cls.attributes(v, 0, shaft)
        thrust, drag, balance = cls.attributes(v, 1, tail)
        power, battery = cls.attributes(v, 2, core)
        extra, brace = cls.attributes(v, 3, ring)
        steering = cls.attributes(v, 4, steer)
        speed = (
            54
            + 4 * power
            + 4 * thrust
            - 3 * mass
            - 2 * drag
            + 12 * ("speed" in mods)
            - 8 * ("efficiency" in mods)
        )
        turn = 10 - flex // 2 - steering + ("stability" in mods) - 2 * ("steering" in mods)
        if flex > 7 and steering == 3:
            turn += 4
        endurance = (
            battery
            - mass
            - thrust // 2
            - 8 * ("speed" in mods)
            - 5 * ("lift" in mods)
            + 10 * ("efficiency" in mods)
        )
        if shaft == (core + v) % 4:
            endurance += 6
        payload = 38 + 4 * strength + 2 * power + extra + 15 * ("lift" in mods)
        margin = (
            strength + balance + brace - power - 4 - 3 * ("steering" in mods) + 4 * ("stability" in mods)
        )
        if thrust >= 8 and ring == 0:
            margin -= 5
        if mass <= 4 and power > 9:
            margin -= 4
        if {"speed", "steering"} <= mods:
            margin -= 3
        return speed, turn, endurance, payload, margin

    def values(self):
        return self.performance(self.v, [self.parts[i] for i in range(5)], self.mods)

    def act(self, a):
        obs = self.apply(a)
        if self.success:
            return obs
        if self.parts:
            # Compare partial designs by averaging over unfilled slots. Scale
            # by completeness so an empty rack cannot earn design credit.
            options = [
                (self.parts[i],) if i in self.parts else range(len(opts))
                for i, opts in enumerate(self.components)
            ]
            scores = [
                self.quality(self.performance(self.v, parts, self.mods)) for parts in product(*options)
            ]
            self.score = len(self.parts) * sum(scores) // (5 * len(scores))
        return obs

    def quality(self, values):
        speed, turn, duration, load, margin = values
        # The next course adds one unit of wear before testing the frame.
        deficits = (100 - speed, 3 * (turn - 5), 30 - duration, 80 - load, 2 * (self.wear + 1 - margin))
        return sum(17 if gap <= 0 else max(0, 14 - gap) for gap in deficits)

    def apply(self, a):
        if a == "read manual":
            return (
                "High power can shake light shafts. Strong rings support aggressive tails. "
                "Speed and lift cost endurance. Efficiency costs speed. Stabilizing slows turns. "
                "Steering stresses the frame, especially at high speed. Matching cores can save energy."
            )
        if a.startswith("inspect"):
            x = a.split()[1]
            i = next(n for n, opts in enumerate(self.components) if x in opts)
            idx = self.components[i].index(x)
            labels = (
                "mass, strength, flexibility",
                "thrust, drag, balance",
                "power, battery",
                "payload bonus, brace",
                "steering",
            )
            return labels[i] + " " + str(self.attributes(self.v, i, idx))
        if a.startswith("install"):
            x = a.split()[1]
            for i, parts in enumerate(self.components):
                if x in parts:
                    self.parts[i] = parts.index(x)
                    if i == 0:
                        self.wear = 0
        elif a.startswith("cast") and len(self.mods) < 2:
            self.mods.add(a.split()[1])
        elif a == "clear charms":
            self.mods.clear()
        elif len(self.parts) == 5 and (a.startswith("test") or a == "full course"):
            values = self.values()
            speed, turn, endurance, payload, margin = values
            if a in ("test speed", "test load", "full course"):
                self.wear += 1
            intact = margin >= self.wear
            if not intact:
                self.wear = 100
            passed = (speed >= 100, turn <= 5, endurance >= 30, payload >= 80, intact)
            readings = [f"{k} {x}" for k, x in zip(self.tests, values[:4])] + [
                "intact" if intact else "frame cracked"
            ]
            if a == "full course":
                results = ", ".join(readings)
                if all(passed):
                    return self.end(True, results + ". Course completed.")
                return results + ". Course interrupted. Revise and retry."
            i = self.tests.index(a.split()[1])
            return readings[i] + (
                " Cracking noise." if not intact else " Vibration." if margin == self.wear else ""
            )
        else:
            return "Check parts or charm limit."
        return f"Fitted {len(self.parts)} of five. Charms {sorted(self.mods)}."
