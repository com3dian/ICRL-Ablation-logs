"""Laboratory and greenhouse tasks."""

from typing import ClassVar

from .base import World


class Potion(World):
    ingredients = (
        "moonstone",
        "dragon blood",
        "unicorn hair",
        "phoenix feather",
        "lacewing",
        "mandrake root",
        "silver dust",
        "flobberworm mucus",
        "dittany",
        "powdered horn",
    )

    def setup(self):
        self.goal = (
            "Brew a potion that completely hides an apple for at least ten minutes without "
            "damage. Begin cold. Add ingredients once, brew, apply, wait and cancel to "
            "inspect the apple. Cancelling ends the test."
        )
        self.books = {
            "read potion textbook": "Cold moonstone starts concealment. Blood or silver strengthens it. "
            "Silver needs mucus added first. Lacewing merely clears the liquid. Horn shrinks fruit.",
            "read herbology notes": "Heat activates the base. Phoenix feather extends duration only "
            "after cooling. Mandrake root shortens it. Dittany weakens concealment.",
            "read safety manual": "Unicorn hair neutralizes blood corrosion. "
            + (
                "This batch of silver scratches fruit."
                if self.v
                else "This batch of blood burns fruit even when neutralized. Use silver instead."
            ),
        }
        self.commands = [
            *self.books,
            *("add " + x for x in self.ingredients),
            "heat",
            "cool",
            "brew potion",
            "apply potion to apple",
            "wait 10 minutes",
            "cancel invisibility",
        ]
        self.mix = {}
        self.temp = "cold"
        self.brewed = self.applied = self.waited = False

    def act(self, a):
        if a in self.books:
            return self.books[a]
        if not self.brewed:
            if a.startswith("add ") and a[4:] not in self.mix:
                self.mix[a[4:]] = self.temp
                return "The liquid clears." if a == "add lacewing" else "Added to the mixture."
            if a in ("heat", "cool") and (a == "heat" or self.temp == "hot"):
                self.temp = "hot" if a == "heat" else "cooled"
                return "The cauldron is " + self.temp + "."
            if a == "brew potion":
                self.brewed = True
                m = self.mix
                silver = "silver dust" in m
                blood = "dragon blood" in m
                stabilized = silver and "flobberworm mucus" in list(m)[: list(m).index("silver dust")]
                self.hidden = (
                    m.get("moonstone") == "cold"
                    and self.temp != "cold"
                    and (blood or stabilized)
                    and "dittany" not in m
                )
                self.lasting = (
                    m.get("phoenix feather") == self.temp == "cooled" and "mandrake root" not in m
                )
                self.damage = bool(
                    blood
                    and (not self.v or "unicorn hair" not in m)
                    or silver
                    and self.v
                    or "powdered horn" in m
                )
                return "The batch settles. Its composition is fixed."
        if a == "apply potion to apple" and self.brewed and not self.applied:
            self.applied = True
            self.score = 30 if self.hidden else 0
            return "The apple vanishes." if self.hidden else "The apple's outline remains visible."
        if a == "wait 10 minutes" and self.applied and not self.waited:
            self.waited = True
            if self.hidden and self.lasting:
                self.score = 60
                return "Ten minutes later the apple remains invisible."
            return "At ten minutes the apple is visible."
        if a == "cancel invisibility" and self.applied:
            return self.end(
                self.score == 60 and not self.damage,
                "The apple is shrunken or scarred."
                if self.damage
                else "The apple has its original size, color and texture.",
            )
        return "Nothing changes."


class Mandrake(World):
    def setup(self):
        self.water = 1 + self.v
        self.goal = (
            "Grow and harvest an adult Mandrake with thick roots, upright green leaves and "
            "a sustained cry. Only waiting advances days. Light starts in shade. Soil is "
            + ("moist." if self.v else "dry.")
        )
        self.commands = [
            "water plant",
            "add fertilizer",
            "move to sunlight",
            "move to shade",
            "repot plant",
            "cast growth charm",
            "cast recovery charm",
            "inspect leaves",
            "inspect soil",
            "inspect roots",
            "read herbology book",
            "wait one day",
            "harvest mandrake",
        ]
        self.growth = self.food = self.flood = 0
        self.sun = self.large = self.sick = self.pause = self.charmed = False
        self.last_charm = False
        self.damaged = self.burn = False

    def act(self, a):
        if a != "cast growth charm":
            self.last_charm = False
        if a == "read herbology book":
            return (
                "Seedlings need two moist shaded days, no feed. Repot immediately at juvenile "
                "stage, then provide feed, sunlight and damp soil for two days. Repotting and "
                "sun dry soil. Finish in shade on dry soil. Avoid flooding and late watering."
            )
        if a == "water plant":
            self.water += 1
            if self.growth >= 4:
                self.damaged = True
        elif a == "add fertilizer":
            self.food += 2
            self.burn |= self.growth < 2
            self.sick |= self.growth >= 4 or self.food > 2
        elif a.startswith("move to"):
            self.sun = a.endswith("sunlight")
        elif a == "repot plant" and self.growth >= 2 and not self.large:
            self.large = True
            self.water = max(0, self.water - 1)
            return "The larger pot drains some water."
        elif a == "cast recovery charm":
            self.pause, self.sick = True, False
        elif a == "cast growth charm":
            self.damaged |= self.last_charm
            self.last_charm = self.charmed = True
            return "Leaves shoot up. The next suitable day accelerates growth."
        elif a == "wait one day":
            self.flood = self.flood + 1 if self.water > 2 else 0
            self.damaged |= self.flood >= 2 or (self.growth >= 2 and not self.large)
            if self.growth < 2:
                good = not self.sun and self.water >= 2
            elif self.growth < 4:
                good = self.sun and self.large and 1 <= self.water <= 2 and self.food > 0
            else:
                good = not self.sun and not self.water and not self.food
            if self.sun:
                self.water = max(0, self.water - 1)
            if good and not self.pause:
                advance = min(
                    2 if self.charmed else 1,
                    (2 if self.growth < 2 else 4 if self.growth < 4 else 5) - self.growth,
                )
                if 2 <= self.growth < 4:
                    self.food -= advance
                self.growth += advance
                self.charmed = False
            elif not good:
                self.sick = True
            self.pause = False
            self.damaged |= self.burn and self.growth >= 2
            self.score = 20 * ((self.growth >= 2) + (self.growth >= 4))
            stage = (
                "seedling",
                "taller seedling",
                "juvenile",
                "branching juvenile",
                "ripening",
                "adult",
            )[self.growth]
            return f"One day passes. Stage: {stage}. " + self.leaves()
        elif a == "inspect leaves":
            return self.leaves()
        elif a == "inspect roots":
            return self.roots()
        elif a == "harvest mandrake":
            healthy = self.growth == 5 and not self.damaged and not self.sick
            self.score += 20 * (self.growth == 5 and not self.damaged) + 15 * (not self.sick)
            return self.end(
                healthy,
                self.roots() + self.leaves() + ("A sustained cry." if healthy else "A faint whimper."),
            )
        elif a != "inspect soil":
            return "No effect."
        return (
            "Soil: "
            + (
                "dry"
                if self.water == 0
                else "slightly dry"
                if self.water == 1
                else "moist"
                if self.water == 2
                else "flooded"
            )
            + (", enriched" if self.food else ", depleted")
            + (", sunny." if self.sun else ", shaded.")
        )

    def leaves(self):
        return "Yellow curled leaves. " if self.sick else "Upright green leaves. "

    def roots(self):
        return (
            "Brittle damaged roots. "
            if self.damaged
            else ("Thick developed roots. " if self.growth == 5 else "Thin growing roots. ")
        )


class Horcrux(World):
    objects = (
        "mirror",
        "ring",
        "diary",
        "goblet",
        "necklace",
        "crown",
        "box",
        "doll",
        "watch",
        "mask",
        "quill",
        "locket",
    )
    tests: ClassVar = {
        "revelio": ("Black smoke. Residue coats your wand.", "No smoke."),
        "communicate": ("A voice answers your thoughts.", "Silence."),
        "reducto": ("It resists pressure.", "Its surface dents."),
        "offer flower": ("The flower wilts.", "The flower stays fresh."),
    }

    def setup(self):
        self.goal = (
            "Find exactly three Horcruxes among twelve artifacts. Select three distinct "
            "objects and destroy together in one irreversible ritual. Start with a clean "
            "wand and one fresh flower. Tests do not destroy artifacts."
        )
        self.commands = [f"{op} {x}" for op in (*self.tests, "select") for x in self.objects]
        self.commands += [
            "destroy together",
            "clean wand",
            "take fresh flower",
            "read soul magic",
            "read testing manual",
        ]
        self.chosen = set()
        self.dirty = self.wilt = False
        # Each decoy lacks at least one of the four reactions.
        masks = (7, 13, 11, 14, 3, 5, 15, 10, 15, 6, 9, 15)
        self.masks = dict(zip(self.objects, masks[3 * self.v :] + masks[: 3 * self.v]))

    def act(self, a):
        if a == "read soul magic":
            return "Only soul vessels show all four: dark smoke, thought response, resistance and life drain."
        if a == "read testing manual":
            return "Smoke residue contaminates later revelations. Replace wilted flowers before reuse."
        if a == "clean wand":
            self.dirty = False
            return "Wand clean."
        if a == "take fresh flower":
            self.wilt = False
            return "Fresh flower ready."
        if a == "destroy together" and len(self.chosen) == 3:
            ok = all(self.masks[x] == 15 for x in self.chosen)
            return self.end(
                ok,
                "Three shadows dissolve. The chamber is clear."
                if ok
                else "A soul fragment still haunts the chamber.",
            )
        if a and a != "destroy together":
            op, x = a.rsplit(" ", 1)
            if op == "select":
                if len(self.chosen) < 3:
                    self.chosen.add(x)
                return "Selected: " + ", ".join(sorted(self.chosen))
            positive = bool(self.masks[x] & (1 << list(self.tests).index(op)))
            if op == "revelio":
                self.dirty |= positive
                positive = self.dirty
            if op == "offer flower":
                if self.wilt:
                    return "Already wilted. No change visible."
                self.wilt = positive
            return self.tests[op][0 if positive else 1]
        return "The ritual requires three objects."


class Diagnosis(World):
    priority = "eafcbidjgh"
    signs = ("unconscious", "glowing", "mute", "petrified", "floating", "invisible")
    pairs = ("01", "02", "13", "24", "03", "12", "35", "45", "14", "05")

    def setup(self):
        self.goal = (
            "Neutralize three magical poisons with at most three doses. Discharge only "
            "after 30 uninterrupted minutes conscious with normal vital signs. Only wait "
            "advances time. "
        )
        self.commands = ["administer antidote " + x for x in "abcdefghij"] + [
            "read poison encyclopedia",
            "read antidote handbook",
            "perform aura test",
            "perform crystal test",
            "examine student",
            "ask student to speak",
            "check vital signs",
            "cast awakening charm",
            "cast revealing charm",
            "cast stabilization charm",
            "wait 10 minutes",
            "discharge student",
        ]
        self.active = set("adg" if not self.v else "bjh")
        self.doses = self.minutes = 0
        self.mask = set()
        self.goal += self.observe()

    def symptoms(self, x):
        return {self.signs[int(i)] for i in self.pairs[ord(x) - 97]}

    def observe(self):
        signs = set().union(*(self.symptoms(x) for x in self.active)) - self.mask
        for hiding, hidden in (
            ("unconscious", "mute"),
            ("invisible", "glowing"),
            ("petrified", "floating"),
        ):
            if hiding in signs:
                signs.discard(hidden)
        return (
            "Visible signs: " + (", ".join(sorted(signs)) or "alert, steady pulse, normal speech") + "."
        )

    def act(self, a):
        if a == "read poison encyclopedia":
            return " | ".join(x + ": " + ", ".join(sorted(self.symptoms(x))) for x in "abcdefghij")
        if a == "read antidote handbook":
            return (
                "Among detected toxins treat earliest first in this priority list: "
                + " > ".join(self.priority)
                + ". Earlier toxins block later remedies. Charms only mask signs for ten minutes. "
                "Aura distinguishes letter pairs ab/cd/ef/gh/ij. Crystal identifies odd letters a,c,e,g,i."
            )
        if a == "perform aura test":
            return "Aura bands: " + ", ".join(
                p for p in ("ab", "cd", "ef", "gh", "ij") if self.active.intersection(p)
            )
        if a == "perform crystal test":
            return "Crystal traces (odd letters only): " + (
                ", ".join(sorted(self.active.intersection("acegi"))) or "none"
            )
        if a.startswith("administer") and self.doses < 3:
            self.doses += 1
            x = a[-1]
            if x == min(self.active, key=self.priority.index):
                self.active.remove(x)
                self.score = (15, 35, 50)[2 - len(self.active)]
            return f"Doses used: {self.doses}. " + self.observe()
        if a.startswith("cast"):
            self.mask.update(
                {
                    "awakening": ("unconscious",),
                    "revealing": ("invisible",),
                    "stabilization": self.signs,
                }[a.split()[1]]
            )
        elif a == "wait 10 minutes":
            self.mask.clear()
            self.minutes += 10 if not self.active else 0
            return f"Ten minutes pass. Stable minutes: {self.minutes}. " + self.observe()
        elif a == "discharge student":
            ok = self.minutes >= 30 and not self.active
            return self.end(
                ok, "Alert and stable for 30 minutes." if ok else "Recovery is not confirmed."
            )
        elif a == "ask student to speak":
            return (
                "No reply."
                if any(s in self.observe() for s in ("unconscious", "mute", "petrified"))
                else "The student answers."
            )
        return self.observe()
