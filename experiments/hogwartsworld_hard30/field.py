"""Plant experiments and discrete dynamics."""

from experiments.hogwartsworld_hard10.base import World


class Fig(World):
    # No matching untreated bloom dates. Each adjustment can be applied once per plant.
    def setup(self):
        self.goal = (
            "Cross a pollen donor with a mother. Obtain deep purple, toxin-free extract stable for 24 hours. "
            "Inspect packets, plant one of each, adjust flowering, advance days, pollinate during "
            "overlap, extract on the following day, certify toxicity and wait 24 hours. Only advance and wait change time."
        )
        self.labels = "abcdefghij" if not self.v else "fhacgijbde"
        self.packets = dict(
            zip(
                self.labels,
                zip(
                    ("fire", "air", "water", "earth", "air", "earth", "fire", "water", "air", "earth"),
                    (2, 2, 3, 4, 4, 6, 6, 5, 6, 4),
                ),
            )
        )
        self.commands = [
            "read packets",
            "read growers notes",
            "read crosses",
            "advance",
            "pollinate",
            "extract",
            "test toxicity",
            "inspect extract",
            "wait 24 hours",
        ]
        self.commands += [f"plant {x} as {y}" for x in self.labels for y in ("donor", "mother")]
        self.commands += [
            f"{op} {part}"
            for part in ("donor", "mother")
            for op in ("light", "cool", "fertilize", "accelerate", "prune")
        ]
        self.beds = {}
        self.treatments = {"donor": set(), "mother": set()}
        self.day = 0
        self.fruit = self.juice = None
        self.clean_test = False

    def bloom(self, part):
        _, day = self.packets[self.beds[part]]
        t = self.treatments[part]
        day += len(t & {"cool", "prune"}) - ("light" in t) - 2 * ("accelerate" in t)
        return range(max(1, day), day + 1 + int("cool" in t and "accelerate" not in t))

    def act(self, a):
        if a == "read packets":
            return " | ".join(f"{x} {kind} day {day}" for x, (kind, day) in sorted(self.packets.items()))
        if a == "read growers notes":
            return (
                "Light advances one day but weakens donor pollen. Cool delays one and adds a day of bloom. "
                "Prune delays one and removes fertilizer toxins. Fertilizer doubles yield. "
                "Acceleration advances two days and shortens bloom, sometimes leaving unstable residue."
            )
        if a == "read crosses":
            return (
                "Fire or air donates to water or earth. Fire-water separates. Air-water carries toxins. "
                "Fire-earth is red. Air-earth gives purple juice. Matching base dates cause sterility. "
                "Only pollen from "
                + ("late donors (day 4 or later)" if self.v else "early donors (before day 4)")
                + " survives storage this season."
            )
        if a.startswith("plant ") and self.day == 0:
            _, x, _, part = a.split()
            if x not in self.beds.values() and part not in self.beds:
                self.beds[part] = x
            return str(self.beds)
        if a.endswith((" donor", " mother")) and not a.startswith("plant"):
            op, part = a.split()
            if part in self.beds and self.day == 0:
                self.treatments[part].add(op)
                return part + " projected flower days " + str(list(self.bloom(part)))
        if len(self.beds) != 2:
            return "Two planted beds needed."
        d, m = (self.packets[self.beds[x]] for x in ("donor", "mother"))
        td, tm = self.treatments["donor"], self.treatments["mother"]
        if a == "advance":
            self.day += 1
            if self.fruit is not None:
                return "Fruit ripe." if self.day == self.fruit + 1 else "Fruit spoiled."
            flowers = [x for x in self.beds if self.day in self.bloom(x)]
            if len(flowers) == 2:
                self.score = 15
            return f"Day {self.day}. Blooming: {', '.join(flowers) or 'none'}."
        if a == "pollinate" and self.fruit is None:
            if (
                not all(self.day in self.bloom(x) for x in self.beds)
                or d[0] not in ("fire", "air")
                or m[0] not in ("water", "earth")
                or "light" in td
                or d[1] == m[1]
            ):
                return "No pollen takes."
            self.fruit = self.day
            self.score = 30
            return "Fruit sets."
        if a == "extract" and self.fruit is not None and self.day == self.fruit + 1 and not self.juice:
            self.juice = "red" if (d[0], m[0]) == ("fire", "earth") else "deep purple"
            self.score += 15 * (self.juice == "deep purple")
            return ("Double yield. " if "fertilize" in td | tm else "One vial. ") + self.juice
        if self.juice:
            toxic = (d[0] == "air" and m[0] == "water") or any(
                "fertilize" in t and "prune" not in t for t in (td, tm)
            )
            stable = (
                d[0] == "air"
                and m[0] == "earth"
                and "accelerate" not in td | tm
                and (d[1] >= 4) == bool(self.v)
            )
            if a == "inspect extract":
                return self.juice
            if a == "test toxicity":
                if not toxic and not self.clean_test:
                    self.score += 20
                    self.clean_test = True
                return "Black test strip. Toxic." if toxic else "Clear strip. No toxins."
            if a == "wait 24 hours":
                return self.end(
                    stable and self.clean_test,
                    ("Unchanged " + self.juice if stable else "Sediment forms")
                    + (
                        ". Clear toxicity certificate." if self.clean_test else ". No clean certificate."
                    ),
                )
        return "No change."


class Nursery(World):
    def setup(self):
        self.goal = (
            "Move five Mandrakes to empty pots on a 2 by 4 grid (1-4 above 5-8). "
            "Only orthogonal neighbors interact. Make all five sing for the first time on the same "
            "night without injury, distress or escape. Declare together. Limited single-night "
            "spells: four sleeps, one calm and one fertilizer. Only dusk advances time. " + self.layout()
        )
        self.commands = ["dusk", "inspect", "read personalities", "read climate", "declare"]
        self.commands += [f"move {x} {n}" for x in "abcde" for n in range(1, 9)]
        self.commands += [f"{op} {x}" for op in ("sleep", "calm", "feed") for x in "abcde"]
        self.remaining = dict(zip("abcde", (3, 2, 4, 3, 4) if not self.v else (2, 3, 4, 4, 3)))
        self.magic = {"sleep": 4, "calm": 1, "feed": 1}
        self.effects = set()
        self.risk = set()
        self.escaped = set()
        self.injured = set()
        self.start_value = self.progress()

    def layout(self):
        self.pos = dict(zip("abcde", (4, 3, 6, 8, 2) if not self.v else (1, 2, 7, 5, 3)))
        return "Starting pots: " + str(self.pos)

    def near(self, x, y):
        a, b = self.pos[x] - 1, self.pos[y] - 1
        return abs(a // 4 - b // 4) + abs(a % 4 - b % 4) == 1

    def stress(self):
        stress = set()
        for x, p in self.pos.items():
            if (p <= 4) != (x in "ac"):
                stress.add(x)
        water = 4 if self.v else 1
        if self.pos["e"] != water + 4:
            stress.add("e")
        if self.pos["d"] != 9 - water:
            stress.add("d")
        if self.near("a", "b") or not self.near("b", "d"):
            stress.add("b")
        if not self.near("a", "c"):
            stress.add("a")
        if not any(self.near("c", x) for x in "abde") or self.near("c", "d"):
            stress.add("c")
        if self.near("e", "c"):
            stress.add("e")
        stress -= {x for op, x in self.effects if op == "calm"}
        return stress

    def progress(self):
        stress = self.stress()
        healthy = self.pos.keys() - self.escaped - self.injured
        # Compare projected maturity dates, including spells queued for dusk.
        dates = {}
        for x in healthy:
            left = self.remaining[x]
            if left and (x in stress or ("sleep", x) in self.effects):
                left += 1
            elif left and ("feed", x) in self.effects:
                left -= 1
            dates[x] = left
        latest = max(dates.values(), default=0)
        # Reward fixing the physical location even while a neighbor is still wrong.
        sites = {"e": 8 if self.v else 5, "d": 5 if self.v else 8}
        habitat = 2 * sum(self.pos[x] == site for x, site in sites.items())
        return habitat + sum(
            5 * (x not in stress)
            + 2 * (4 - self.remaining[x])
            - 3 * (latest - dates[x])
            - 3 * (x in self.risk)
            + 4 * (self.remaining[x] == 0 and latest == 0)
            for x in healthy
        )

    def act(self, a):
        obs = self.apply(a)
        if not self.success:
            self.score = max(0, self.progress() - self.start_value)
        return obs

    def apply(self, a):
        if a == "read personalities":
            return (
                "Aggressive a frightens timid b and needs social c to calm it. b needs territorial d. "
                "c needs company but d attacks c. Solitary e avoids c. Two consecutive stressful nights "
                "cause permanent harm. A singer escapes next dusk."
            )
        if a == "read climate":
            return (
                "Top sunny for a,c. Bottom shaded for b,d,e. Water at "
                + ("right" if self.v else "left")
                + " edge for e. Heater opposite for d. Rest pauses growth only. Calm suppresses one "
                "plant's stress. Feed gives double growth. Overshooting maturity causes escape."
            )
        if a.startswith("move"):
            _, x, n = a.split()
            if int(n) not in self.pos.values():
                self.pos[x] = int(n)
            return str(self.pos)
        if a and a.split()[0] in self.magic:
            op, x = a.split()
            if self.magic[op] and (op, x) not in self.effects:
                self.magic[op] -= 1
                self.effects.add((op, x))
            return f"Next night {sorted(self.effects)}. Left {self.magic}."
        if a == "dusk":
            stress = self.stress()
            self.injured |= stress & self.risk
            self.risk = stress
            for x in self.pos:
                if self.remaining[x] <= 0:
                    self.escaped.add(x)
                elif x not in stress and ("sleep", x) not in self.effects:
                    self.remaining[x] -= 1 + int(("feed", x) in self.effects)
                    if self.remaining[x] < 0:
                        self.escaped.add(x)
            self.effects.clear()
        view = (
            f"Pots {self.pos}. Growth nights left {self.remaining}. Stressed {sorted(self.risk)}, "
            f"injured {sorted(self.injured)}, escaped {sorted(self.escaped)}."
        )
        if a == "declare":
            ok = all(n == 0 for n in self.remaining.values()) and not (
                self.escaped or self.injured or self.risk
            )
            return self.end(ok, view + (" All five sing." if ok else " No chorus."))
        return view


class Accident(World):
    parts = ("controller", "amplifier", "heater", "lamp", "cooler", "pump", "vent", "barrier")

    def setup(self):
        self.goal = (
            "Find two independent faults behind a greenhouse explosion. Mark two root devices and "
            "repair them. Run the simulation and submit only after all eight operate safely for 24h. "
            "Restart restores the original faults. Patches to downstream symptoms can hide the blast."
        )
        self.roots = ({"controller", "cooler"}, {"amplifier", "pump"})[self.v]
        self.commands = ["read logs", "simulate", "restart", "submit", "inspect traces"]
        self.commands += [
            op + " " + x
            for x in self.parts
            for op in ("repair", "disable", "restore", "mark", "inspect")
        ]
        self.clear()

    def clear(self):
        self.fixed = set()
        self.off = set()
        self.marked = set()
        self.result = None
        self.score = 0

    def propagate(self, hour):
        bad = set(self.roots) - self.fixed - self.off
        for t, source, dest in [
            (1, "controller", "amplifier"),
            (1, "pump", "cooler"),
            (2, "amplifier", "lamp"),
            (2, "amplifier", "heater"),
            (4, "cooler", "heater"),
            (6, "lamp", "vent"),
            (12, "vent", "barrier"),
        ]:
            if hour >= t and source in bad and dest not in self.fixed | self.off:
                bad.add(dest)
        if hour >= 18 and {"heater", "cooler"} <= bad and "barrier" not in self.fixed | self.off:
            bad.add("barrier")
        return bad

    def act(self, a):
        if a == "restart":
            self.clear()
            return "Original incident restored."
        if a == "read logs":
            return (
                "Heat spike, plant surge, gas, rupture. Some sensor clocks lag. Compare interventions."
            )
        if a == "inspect traces":
            return " | ".join(f"{h}h alarms {sorted(self.propagate(h))}" for h in (2, 6, 12, 24))
        if a == "simulate":
            bad = self.propagate(24)
            safe = not bad or ("barrier" not in bad and "barrier" not in self.off)
            normal = not bad and not self.off
            self.result = (safe, normal)
            self.score = 20 * safe + 20 * normal
            return (
                f"At 6h abnormal {sorted(self.propagate(6))}. At 24h abnormal {sorted(bad)}, "
                f"offline {sorted(self.off)}. " + ("Greenhouse intact." if safe else "Explosion.")
            )
        if a == "submit":
            if self.result is None:
                return self.end(False, "No valid simulation.")
            self.score += 15 * len(self.roots & self.marked)
            ok = self.result[1] and self.marked == self.roots
            return self.end(
                ok,
                "All systems stable. Incident reconstructed." if ok else "Incident report incomplete.",
            )
        if not a:
            return "No change."
        op, x = a.split()
        if op == "mark":
            if len(self.marked) < 2:
                self.marked.add(x)
            return "Marked: " + str(sorted(self.marked))
        if op == "inspect":
            return x + (
                " offline" if x in self.off else " abnormal" if x in self.propagate(24) else " normal"
            )
        self.result = None
        self.score = 0
        if op == "repair":
            self.fixed.add(x)
        elif op == "disable":
            self.off.add(x)
        else:
            self.off.discard(x)
        return f"{op} {x}. Run again."
