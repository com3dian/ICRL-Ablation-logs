"""Deterministic design and allocation experiments."""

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
            "A stable full test binds it for good. Release a partial bond before moving it."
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

    def interference(self, order):
        collisions = []
        for i in range(5):
            j, k = [self.labels.index(x) for x in order[i : i + 2]]
            if self.cores[j] == self.cores[k] == "phoenix" or self.style[j] == self.style[k] == "attack":
                collisions.append(f"{i + 1}/{i + 2}")
        return collisions

    def act(self, a):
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
        if n in self.stable:
            return "Fully bonded. Beam stable."
        if a.startswith("release"):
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
                self.score = 10 * len(self.stable) + 10 * (len(self.stable) == 6)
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
            choice = tuple(self.choices[k] for k in ("feed", "home", "cast"))
            years, self.vitality = self.cycle(self.v, choice, self.vitality)
            self.choices.clear()
            self.ages.append(years)
            self.score += min(30, years // 4)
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
            "it. Design changes invalidate test results. Full course ends the trial."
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
        self.passed = set()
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

    def act(self, a):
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
            values = self.performance(self.v, [self.parts[i] for i in range(5)], self.mods)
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
                self.score = 15 * sum(passed)
                return self.end(
                    all(passed),
                    ", ".join(readings)
                    + (". Course completed." if all(passed) else ". Course interrupted."),
                )
            i = self.tests.index(a.split()[1])
            if passed[i]:
                self.passed.add(i)
            if not intact:
                self.passed.discard(4)
            self.score = 15 * len(self.passed)
            return readings[i] + (
                " Cracking noise." if not intact else " Vibration." if margin == self.wear else ""
            )
        else:
            return "Check parts or charm limit."
        self.passed.clear()
        self.score = 0
        return f"Fitted {len(self.parts)} of five. Charms {sorted(self.mods)}."
