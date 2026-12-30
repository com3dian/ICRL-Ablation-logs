from functools import lru_cache
from itertools import pairwise, product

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
        matched = {n: x for n, x in self.held.items() if self.compatible(n, x)}
        pairs = sum(
            bool(x and y and not self.clash(x, y))
            for x, y in pairwise(matched.get(i) for i in range(1, 7))
        )
        self.score = (
            (4 + 3 * self.extendible(matched)) * len(matched) + 2 * len(self.stable) + 6 * pairs
        )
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

    def apply(self, a):
        if a != "full course" or len(self.parts) != 5:
            return super().apply(a)
        self.wear += 1
        speed, turn, endurance, load, margin = self.values()
        if margin < self.wear:
            self.wear = 100
        passed = (speed >= 102, turn <= 4, endurance >= 32, load >= 85, margin >= self.wear)
        if all(passed):
            return self.end(True, "Course completed.")
        return (
            "Course interrupted. Failed: "
            + ", ".join(x for x, ok in zip(self.tests, passed) if not ok)
            + ". Revise and retry."
        )
