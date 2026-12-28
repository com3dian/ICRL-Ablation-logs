"""Incomplete records, bounded inference and controlled sampling."""

from experiments.hogwartsworld_hard10.base import World


class Ranking(World):
    def ballot(self, labels, length):
        self.entries = []
        self.length = length
        self.commands.extend(["rank " + x for x in labels] + ["undo", "submit"])
        self.goal += f" Rank {length} distinct labels in order and submit once."

    def act(self, a):
        if a == "submit":
            if len(self.entries) != self.length:
                return self.end(False, "Incomplete filing.")
            return self.grade()
        if a.startswith("rank") or a == "undo":
            if a == "undo":
                if self.entries:
                    self.entries.pop()
            elif len(self.entries) < self.length and a[-1] not in self.entries:
                self.entries.append(a[-1])
            return "Filed: " + ", ".join(self.entries)
        return self.observe(a) if a else "No reading."


class Unicorn(Ranking):
    traits = ("gold", "silver", "short horn", "silver-white", "white")

    def setup(self):
        self.goal = (
            "Order eight unicorns youngest first. Ages 1 through 8 each occur once. "
            "Reconcile developmental anomalies with the diary and rescue records. "
            "Each physical reading gives a band, not an exact birth date."
        )
        self.labels = ("fcbgahed", "hdeacbgf")[self.v]
        self.events = dict(
            zip(
                self.labels,
                ("growth diet", "none", "freeze", "none", "illness regrowth", "growth", "diet", "none"),
            )
        )
        self.commands = ["read guide", "read diary", "read rescues"] + [
            f"{op} {x}" for x in "abcdefgh" for op in ("examine", "teeth", "rings", "aura", "history")
        ]
        self.ballot("abcdefgh", 8)

    def observe(self, a):
        s = self.labels
        if a == "read guide":
            return (
                "Age bands 0-1 gold, 2-3 silver, 4-5 short horn, 6-7 silver-white, 8+ white. "
                "Growth adds two to coat and horn age. Freeze subtracts one from all development. "
                "Teeth index = floor((development + diet bonus 2)/3). Aura index = floor((development "
                "- illness penalty 2)/3). Rings = max(0, coat age minus 3), reset to zero by regrowth."
            )
        if a == "read diary":
            return f"{s[3]} is three years older than {s[0]}. {s[1]} is younger than {s[2]}. {s[6]} and {s[7]} are one year apart."
        if a == "read rescues":
            return f"{s[5]} is two years older than {s[3]}. {s[4]} is older than {s[2]} but younger than {s[6]}."
        op, x = a.split()
        age = self.labels.index(x) + 1
        e = self.events[x]
        dev = age - int("freeze" in e)
        coat = dev + 2 * ("growth" in e)
        return {
            "history": e,
            "examine": self.traits[min(4, coat // 2)],
            "teeth": str((dev + 2 * ("diet" in e)) // 3),
            "rings": str(0 if "regrowth" in e else max(0, coat - 3)),
            "aura": str((dev - 2 * ("illness" in e)) // 3),
        }[op]

    def grade(self):
        correct = sum(
            self.labels.index(x) < self.labels.index(y)
            for i, x in enumerate(self.entries)
            for y in self.entries[i + 1 :]
        )
        self.score = round(100 * correct / 28)
        return self.end(
            correct == 28,
            "Chronology seals illuminate in sequence."
            if correct == 28
            else "The birth archive rejects this order.",
        )


class Lifespans(Ranking):
    # Birth-relative years. Missing wake dates range over all integers in [lo, hi].
    # Each record: calendar span, suspension start, earliest/latest wake,
    # accelerated interval, slow interval, rejuvenation year and amount, loop interval.
    records = (
        (129, 20, 36, 39, 12, 54, 30, 50, 62, 7, 70, 80),
        (114, 10, 26, 30, 20, 46, 32, 60, 80, 8, 24, 41),
        (98, 15, 26, 29, 25, 55, 31, 43, 50, 6, 40, 52),
        (109, 5, 21, 24, 20, 30, 20, 48, 36, 9, 10, 25),
        (95, 8, 26, 30, 16, 42, 38, 72, 48, 10, 50, 62),
        (90, 19, 33, 37, 12, 49, 26, 60, 38, 6, 20, 31),
        (88, 3, 14, 18, 8, 25, 30, 48, 22, 10, 29, 46),
        (72, 10, 15, 21, 10, 34, 32, 52, 22, 16, 25, 38),
    )

    def setup(self):
        self.goal = (
            "Identify the three longest final biological lifespans, longest first. "
            "Wake dates are uncertain. Prove the same ordering for every possible date. "
            "Years in event files are relative to birth."
        )
        self.labels = ("fcahbgde", "bhdacefg")[self.v]
        self.commands = ["read manual"] + [
            f"{op} {x}"
            for x in "abcdefgh"
            for op in ("registry", "medical", "temporal", "remains", "witness")
        ]
        self.bounds = {}
        for i, x in enumerate(self.labels):
            r = self.record(x)
            ages = [self.age(r, w) for w in range(r[2], r[3] + 1)]
            self.bounds[x] = (min(ages), max(ages))
        self.ballot("abcdefgh", 3)

    def record(self, x):
        r = list(self.records[self.labels.index(x)])
        if self.v:
            r[0] += 2 * (self.labels.index(x) % 3)
        return r

    @staticmethod
    def age(r, wake):
        span, start, _, _, fast, end, slow, stop, year, loss, first, last = r
        age = 0
        for t in range(span):
            if t == year:
                age = max(0, age - loss)
            if start <= t < wake:
                continue
            rate = 2 ** (int(fast <= t < end) - int(slow <= t < stop))
            age += rate * (1 + int(first <= t < last))
        return age

    def observe(self, a):
        if a == "read manual":
            return (
                "Intervals exclude right endpoint. At the start of the rejuvenation year subtract "
                "the listed loss once, floor zero. Normal rate 1, fast x2, slow x0.5. Suspension "
                "overrides both. Loop doubles each year's net aging, never the loss. Witness bounds inclusive."
            )
        op, x = a.split()
        span, start, _, _, fast, end, slow, stop, year, loss, first, last = self.record(x)
        lo, hi = self.bounds[x]
        birth = 1700 + 7 * ord(x) % 53
        return {
            "registry": f"Born {birth}, died {birth + span}.",
            "medical": f"Asleep from {start}, wake page torn. Fast {fast}-{end}. Slow {slow}-{stop}.",
            "temporal": f"Loss {loss} at year {year}. Loop {first}-{last}.",
            "remains": f"Between {max(0, int(lo // 25) * 25 - 25)} and {int(hi // 25) * 25 + 50} biological years.",
            "witness": "Wake bounds " + str(self.record(x)[2:4]),
        }[op]

    def grade(self):
        target = sorted(self.bounds, key=self.bounds.get, reverse=True)[:3]
        self.score = 25 * sum(x == y for x, y in zip(target, self.entries))
        ok = target == self.entries
        return self.end(
            ok,
            "The three intervals outrank all other records in that order."
            if ok
            else "The age intervals contradict the ranking.",
        )


class Sampling(Ranking):
    samples = ((12, 18, 15), (8, 40, 42), (20, 22, 21), (13, 14, 12), (35, 36, 37), (17, 18, 19))

    def setup(self):
        self.goal = (
            "Rank the three shortest species by the mean natural lifespan of three fixed "
            "simulated individuals, shortest first. Each chamber runs four specimens per attempt. "
            "One displays half time. Calibrate with the 20-year crystal. Scans are bounds on "
            "true means. The mirror only distinguishes gaps above five years."
        )
        self.rows = dict(zip(("abcdef", "ebfacd")[self.v], self.samples))
        self.uses = {"x": 4, "y": 4}
        self.commands = ["calibrate x", "calibrate y"] + ["scan " + x for x in self.rows]
        self.commands += [f"compare {x} {y}" for x in "abcdef" for y in "abcdef" if x < y]
        self.commands += [f"measure {x}{n} in {c}" for x in self.rows for n in "123" for c in "xy"]
        self.ballot("abcdef", 3)

    def mean(self, x):
        return sum(self.rows[x]) / 3

    def observe(self, a):
        if a.startswith("scan"):
            low = 10 * int(self.mean(a[-1]) // 10)
            return f"Mean in [{low},{low + 15}]."
        if a.startswith("compare"):
            _, x, y = a.split()
            gap = self.mean(x) - self.mean(y)
            return "Indistinguishable." if abs(gap) <= 5 else (x if gap < 0 else y) + " is shorter."
        c = a[-1]
        scale = 0.5 if c == "yx"[self.v] else 1
        if a.startswith("calibrate"):
            return f"Reference expires at {20 * scale} displayed years."
        if not self.uses[c]:
            return "Chamber spent."
        self.uses[c] -= 1
        x, n = a.split()[1]
        return f"Display {self.rows[x][int(n) - 1] * scale} years. Runs left {self.uses[c]}."

    def grade(self):
        target = sorted(self.rows, key=self.mean)[:3]
        self.score = 20 * len(set(target) & set(self.entries)) + 10 * sum(
            x == y for x, y in zip(target, self.entries)
        )
        ok = target == self.entries
        return self.end(
            ok, "The three means agree with the ranked archive." if ok else "The sample means disagree."
        )
