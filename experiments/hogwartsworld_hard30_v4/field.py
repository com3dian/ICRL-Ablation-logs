from experiments.hogwartsworld_hard10.base import World
from experiments.hogwartsworld_hard30.field import Nursery as BaseNursery


class Nursery(BaseNursery):
    def setup(self):
        super().setup()
        self.goal += f" Remaining growth nights: {self.remaining}. Injury, escape or early solo maturity ends the attempt."
        self.baseline = self.progress()

    def progress(self):
        p = self.pos
        habitat = sum(
            (
                p["a"] <= 4,
                p["b"] > 4,
                p["c"] <= 4,
                p["d"] == (5 if self.v else 8),
                p["e"] == (8 if self.v else 5),
                self.near("a", "c"),
                not self.near("b", "a"),
                self.near("b", "d"),
                not self.near("c", "d"),
                not self.near("e", "c"),
            )
        )
        dates = []
        # Keep layout and planned synchronization separate. Actual stress
        # affects the remaining growth counters when dusk resolves.
        for x, left in self.remaining.items():
            delay = ("sleep", x) in self.effects
            dates.append(
                left + int(delay) - int(not delay and ("feed", x) in self.effects) if left else 0
            )
        spread = sum(max(dates) - n for n in dates)
        return 4 * habitat + max(0, 30 - 5 * spread) + 5 * (4 - max(self.remaining.values()))

    def act(self, a):
        obs = self.apply(a)
        if self.success:
            return obs
        left = self.remaining.values()
        if self.injured or self.escaped or (min(left) == 0 and max(left) > 0):
            self.score = max(0, self.score - 15)
            return self.end(False, obs + " Synchrony lost.")
        # Start at zero, preserving the differences between subsequent layouts.
        self.score = max(0, self.progress() - self.baseline)
        return obs


class Accident(World):
    parts = "abcdefghij"

    def setup(self):
        self.goal = (
            "Find three independent faults in runes a-j. Mark and repair all three. "
            "Three permanent repairs per attempt. Disable/restore to probe propagation. "
            "Zones: growth abcd, thermal efg, protection hij. All ten must operate for 24h. "
            "Simulate after the last intervention, then submit."
        )
        self.commands = ["read logs", "inspect traces", "simulate", "submit"] + [
            f"{op} {x}"
            for op in ("mark", "unmark", "disable", "restore", "repair", "inspect")
            for x in self.parts
        ]
        self.order = "dbjgeachfi" if self.v else self.parts
        self.roots = set(self.order[::4])
        self.fixed = set()
        self.off = set()
        self.marked = set()
        self.result = None

    def propagate(self, hour, permanent=False):
        blocked = self.fixed if permanent else self.fixed | self.off
        bad = self.roots - blocked
        for t, src, dst in [
            (1, 0, 1),
            (1, 4, 5),
            (2, 1, 2),
            (2, 1, 3),
            (3, 5, 6),
            (3, 8, 6),
            (6, 2, 7),
            (6, 5, 7),
            (12, 7, 9),
        ]:
            if hour >= t and self.order[src] in bad and self.order[dst] not in blocked:
                bad.add(self.order[dst])
        if hour >= 18 and {self.order[3], self.order[6]} <= bad and self.order[9] not in blocked:
            bad.add(self.order[9])
        return bad

    def report(self, h):
        bad = self.propagate(h)
        counts = [len(bad.intersection(z)) for z in ("abcd", "efg", "hij")]
        return f"{h}h abnormal (growth, thermal, protection) {counts}, offline {sorted(self.off)}."

    def act(self, a):
        if a == "read logs":
            return "Faults propagate through shared runes. Patching downstream can mask an explosion."
        if a == "inspect traces":
            return " ".join(self.report(h) for h in (2, 6, 12, 24))
        bad = self.propagate(24)
        if a == "simulate":
            self.result = not bad and not self.off
            msg = self.report(24) + (" Explosion." if self.order[9] in bad else " Greenhouse intact.")
        elif a == "submit":
            ok = self.result and self.marked == self.roots and self.fixed == self.roots
            return self.end(ok, "Incident resolved." if ok else "Incomplete incident report.")
        elif a:
            op, x = a.split()
            if op == "inspect":
                return x + (" offline" if x in self.off else " abnormal" if x in bad else " normal")
            if op in ("mark", "unmark"):
                if op == "unmark":
                    self.marked.discard(x)
                elif len(self.marked) < 3:
                    self.marked.add(x)
                msg = f"Marked {sorted(self.marked)}."
            else:
                if op == "repair":
                    if len(self.fixed) == 3:
                        return "No repairs left."
                    self.fixed.add(x)
                elif op == "disable":
                    self.off.add(x)
                else:
                    self.off.discard(x)
                self.result = None
                msg = f"{a}. Repairs left {3 - len(self.fixed)}."
        else:
            return "No change."
        # Evaluate permanent repairs with temporary isolation lifted.
        bad = self.propagate(24, permanent=True)
        self.score = (
            15 * len(self.roots & self.fixed)
            + 5 * len(self.roots & self.marked)
            + 15 * (10 - len(bad)) // 10
            + 10 * (self.order[9] not in bad)
            + 10 * (not bad and not self.off)
        )
        return msg
