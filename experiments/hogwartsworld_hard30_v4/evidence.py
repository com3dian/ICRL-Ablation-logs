"""Ranking tasks with reversible credit for the current ballot."""

from experiments.hogwartsworld_hard30 import evidence as v3


class Ballot:
    def act(self, a):
        obs = super().act(a)
        if not self.success:
            self.score = self.credit()
        return obs

    def credit(self):
        target = self.top()
        return sum(25 if x == y else 10 if x in target else 0 for x, y in zip(self.entries, target))


class OriginalUnicorn(Ballot, v3.Unicorn):
    def observe(self, a):
        s = self.labels
        if a == "read diary":
            return f"{s[3]} is older than {s[0]}. {s[1]} is younger than {s[2]}. {s[6]} and {s[7]} are one year apart."
        if a == "read rescues":
            return f"{s[5]} is older than {s[3]}. {s[4]} is older than {s[2]} but younger than {s[6]}."
        return super().observe(a)

    def credit(self):
        return 3 * sum(
            self.labels.index(x) < self.labels.index(y)
            for i, x in enumerate(self.entries)
            for y in self.entries[i + 1 :]
        )


class Unicorn(OriginalUnicorn):
    def credit(self):
        # Undo restores the previous ballot, including any clipped penalty.
        return max(0, sum(10 if x == y else -5 for x, y in zip(self.entries, self.labels)))


class Lifespans(Ballot, v3.Lifespans):
    def top(self):
        return sorted(self.bounds, key=self.bounds.get, reverse=True)[:3]

    def observe(self, a):
        if a.startswith("remains "):
            lo, hi = self.bounds[a[-1]]
            # Overlapping coarse bands, always enclosing the full wake interval.
            base = 75 if lo >= 100 else 50 if hi > 75 else 25
            return f"Between {base} and {base + 75} biological years."
        return super().observe(a)


class EvidenceLifespans(Lifespans):
    required = {"registry", "medical", "temporal", "witness"}

    def setup(self):
        super().setup()
        self.files = {}

    def observe(self, a):
        if a and a != "read manual":
            op, label = a.split()
            self.files.setdefault(label, set()).add(op)
        return super().observe(a)

    def credit(self):
        # Remains provide a coarse bound but cannot replace a missing event file.
        evidence = sum(2 + 3 * (self.required <= files) for files in self.files.values())
        ranking = sum(20 if x == y else -5 for x, y in zip(self.entries, self.top()))
        return max(0, min(15, evidence) + ranking)


class Sampling(Ballot, v3.Sampling):
    samples = ((15, 22, 8), (22, 16, 19), (13, 23, 15), (17, 8, 17), (26, 33, 22), (9, 11, 28))

    def setup(self):
        super().setup()
        self.goal = self.goal.replace("four specimens", "three specimens")
        self.uses = dict.fromkeys("xy", 3)

    def top(self):
        return sorted(self.rows, key=self.mean)[:3]


class ExplorationSampling(Sampling):
    def setup(self):
        super().setup()
        self.calibrated = set()
        self.measured = set()
        self.previous = set()

    def restore_history(self, history):
        # Only committed attempts count. A partial attempt is replayed by the
        # runner, so retries and restarts must not pre-credit those samples.
        self.previous = {
            step["action"].split()[1]
            for attempt in history
            for step in attempt["steps"]
            if step["action"].startswith("measure ") and step["observation"].startswith("Display ")
        }

    def observe(self, a):
        if a.startswith("calibrate "):
            self.calibrated.add(a[-1])
        elif a.startswith("measure ") and self.uses[a[-1]]:
            self.measured.add(a.split()[1])
        return super().observe(a)

    def credit(self):
        score = 2 * (len(self.calibrated) + len(self.measured))
        combined = self.previous | self.measured
        for label in self.rows:
            specimens = {label + n for n in "123"}
            if specimens <= self.measured:
                score += 4
            if specimens <= combined and not specimens <= self.previous:
                score += 2
        target = self.top()
        score += sum(20 if x == y else -5 if x in target else -10 for x, y in zip(self.entries, target))
        # Ballot.credit runs before the step limit is applied. Only an explicit
        # failed submission has ended the episode here.
        return score - 10 * self.finished
