from functools import lru_cache
from itertools import combinations, pairwise, permutations, product

from experiments.hogwartsworld_hard30 import design as v3


class Wands(v3.Wands):
    fits = ("abc", "bcd", "cde", "def", "efa", "fab")

    def setup(self):
        super().setup()
        self.goal = (
            "Hidden resonance depends on the pair. Probe adjacent grips or test the group. " + self.goal
        )
        self.commands.extend(f"probe pair {n} {n + 1}" for n in range(1, 6))

    def clash(self, x, y):
        return "".join(sorted((self.profile(x), self.profile(y)))) in ("ab", "ac", "de", "ef")

    def extendible(self, matched):
        # Augmenting paths for unassigned pupils. Ignore adjacency here.
        owners = {}
        free = set(self.labels) - set(matched.values())

        def augment(n, seen):
            for x in sorted(free):
                if x not in seen and self.compatible(n, x):
                    seen.add(x)
                    if x not in owners or augment(owners[x], seen):
                        owners[x] = n
                        return True
            return False

        return all(augment(n, set()) for n in range(1, 7) if n not in matched)

    def act(self, a):
        if a == "read resonance":
            return "Some adjacent pairs interfere despite stable individual beams."
        if a.startswith("probe pair"):
            x, y = [self.held.get(int(n)) for n in a.split()[-2:]]
            if not x or not y:
                return "Both pupils need wands."
            return "Interference." if self.clash(x, y) else "Quiet."
        obs = self.apply(a)
        if self.success:
            return obs
        if obs.startswith("Collisions:"):
            obs = f"Interfering pairs: {len(self.interference([self.held[n] for n in range(1, 7)]))}."
        self.score = self.match_score()
        return obs

    def match_score(self):
        matched = {n: x for n, x in self.held.items() if self.compatible(n, x)}
        pairs = sum(
            bool(x and y and not self.clash(x, y))
            for x, y in pairwise(matched.get(i) for i in range(1, 7))
        )
        return (4 + 3 * self.extendible(matched)) * len(matched) + 2 * len(self.stable) + 6 * pairs


class GlobalWands(Wands):
    def setup(self):
        super().setup()
        self.discovered = set()
        if not hasattr(self, "solutions"):
            self.solutions = [
                order for order in permutations(self.labels)
                if all(self.compatible(n, x) for n, x in enumerate(order, 1))
                and not self.interference(order)
            ]

    def match_score(self):
        # Compare against one coherent completion, even if a future instance
        # admits several. Recompute from held grips so release reverses credit.
        def credit(order):
            total = 0
            for n, x in self.held.items():
                if order[n - 1] == x:
                    total += 10 + 3 * (n in self.stable)
                else:
                    total -= 5 if self.compatible(n, x) else 10
            return total

        return max(map(credit, self.solutions)) + 2 * len(self.discovered)

    def act(self, a):
        obs = super().act(a)
        if a.startswith("probe pair"):
            x, y = (self.held.get(int(n)) for n in a.split()[-2:])
            if x and y and self.clash(x, y):
                self.discovered.add(frozenset((x, y)))
                self.score = self.match_score()
        return obs


OPTIONS = tuple(product(range(3), repeat=3))


@lru_cache(maxsize=1024)
def future(v, remaining, ash):
    if not remaining:
        return 0
    return max(
        years + future(v, remaining - 1, next_ash)
        for years, next_ash in (v3.Phoenix.cycle(v, c, ash) for c in OPTIONS)
    )


class Phoenix(v3.Phoenix):
    def setup(self):
        super().setup()
        self.banked = 0

    def forecast(self, choices):
        remaining = 2 - len(self.ages)
        values = []
        for c in OPTIONS:
            if all(c[i] == choices[k] for i, k in enumerate(("feed", "home", "cast")) if k in choices):
                years, ash = self.cycle(self.v, c, self.vitality)
                values.append(years + future(self.v, remaining, ash))
        return sum(values) / len(values)

    def preview(self):
        # Rebuild in canonical order so edits cannot accumulate extra points.
        chosen = {}
        credit = 0
        for key in ("feed", "home", "cast"):
            if key not in self.choices:
                continue
            values = [self.forecast({**chosen, key: i}) for i in range(3)]
            chosen[key] = self.choices[key]
            spread = max(values) - min(values)
            credit += 5 if not spread else 1 + round(4 * (values[chosen[key]] - min(values)) / spread)
        return credit

    def act(self, a):
        if a == "advance" and len(self.choices) == 3:
            self.banked += self.preview()
            if len(self.ages) < 2:
                best = max(
                    years + future(self.v, 2 - len(self.ages), ash)
                    for years, ash in (self.cycle(self.v, c, self.vitality) for c in OPTIONS)
                )
                self.banked += max(0, 10 - (best - self.forecast(self.choices)) // 4)
        obs = self.apply(a)
        if not self.success:
            self.score = int(self.banked) + self.preview() + min(15, sum(self.ages) // 20)
        return obs


class ReachablePhoenix(v3.Phoenix):
    def setup(self):
        super().setup()
        self.banked = 0

    def ceiling(self):
        """Best three-life total holding the current partial choices fixed."""
        options = [
            (self.choices[key],) if key in self.choices else range(3)
            for key in ("feed", "home", "cast")
        ]
        if len(self.ages) == 3:
            return sum(self.ages)
        remaining = 2 - len(self.ages)
        outcomes = (self.cycle(self.v, choice, self.vitality) for choice in product(*options))
        best = max(years + future(self.v, remaining, ash) for years, ash in outcomes)
        return sum(self.ages) + best

    def act(self, a):
        if a == "advance" and len(self.choices) == 3:
            # apply() calls act("inspect ashes") even after the third life.
            # Commit the existing potential once and leave inspections inert.
            obs = self.apply(a)
            if not self.success:
                self.score += -20 if self.finished else 5
                # Keep the shortfall separate so the next life does not
                # charge the same lost years a second time.
                self.banked = max(self.banked + 5, self.score)
            return obs

        obs = self.apply(a)
        if a and a.split()[0] in ("feed", "home", "cast"):
            # Compare absolute potentials so a correction refunds the deficit
            # and a repeated edit cannot accumulate points.
            gap = max(0, 300 - self.ceiling())
            self.score = self.banked + (5 * len(self.choices) if not gap else -((gap + 2) // 3))
        return obs


class Broom(v3.Broom):
    def setup(self):
        super().setup()
        self.goal = (
            self.goal.replace("100 km/h", "102 km/h")
            .replace("<=5 m", "<=4 m")
            .replace("30 min", "32 min")
            .replace("80 kg", "85 kg")
        )

    def quality(self, values):
        speed, turn, duration, load, margin = values
        # The next course adds one unit of wear before testing the frame.
        deficits = (102 - speed, 3 * (turn - 4), 32 - duration, 85 - load, 2 * (self.wear + 1 - margin))
        return sum(18 if gap <= 0 else max(0, 16 - gap) for gap in deficits)

    @staticmethod
    def course_checks(values, wear):
        speed, turn, endurance, load, margin = values
        return speed >= 102, turn <= 4, endurance >= 32, load >= 85, margin >= wear

    def apply(self, a):
        if a != "full course" or len(self.parts) != 5:
            return super().apply(a)
        self.wear += 1
        passed = self.course_checks(self.values(), self.wear)
        if not passed[-1]:
            self.wear = 100
        if all(passed):
            return self.end(True, "Course completed.")
        return (
            "Course interrupted. Failed: "
            + ", ".join(x for x, ok in zip(self.tests, passed) if not ok)
            + ". Revise and retry."
        )


class FeasibleBroom(Broom):
    @classmethod
    @lru_cache(maxsize=2)
    def winning_designs(cls, variation):
        charms = [frozenset(c) for n in range(3) for c in combinations(cls.charms, n)]
        return tuple(
            (parts, mods)
            for parts in product(*(range(len(options)) for options in cls.components))
            for mods in charms
            if all(cls.course_checks(cls.performance(variation, parts, mods), wear=1))
        )

    def setup(self):
        super().setup()
        self.failures = 0

    def design_score(self):
        # Match one coherent design. Missing components and uncast charms are
        # free. Replacing a mismatched choice also refunds its old penalty.
        best = max(
            sum(10 if parts[i] == x else -10 for i, x in self.parts.items())
            + sum(5 if charm in mods else -5 for charm in self.mods)
            for parts, mods in self.winning_designs(self.v)
        )
        if len(self.parts) == 5:
            # One fresh course adds one unit of wear. Actual wear still
            # determines success, but repairing the same shaft earns nothing.
            best += 6 * sum(self.course_checks(self.values(), wear=1))
        return best

    def act(self, a):
        obs = self.apply(a)
        if not self.success:
            if a == "full course" and len(self.parts) == 5:
                self.failures += 1
            self.score = self.design_score() - 10 * self.failures
        return obs
