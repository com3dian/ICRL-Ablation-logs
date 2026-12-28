"""An invented four-generation archive. No outside genealogy is required."""

from itertools import combinations

from experiments.hogwartsworld_hard10.base import World


class Tapestry(World):
    def setup(self):
        self.goal = (
            "Restore a simulated family history. Four branch links for g-j are missing. Exactly one "
            "of documents 1-5 lies. Other sources are reliable. File the heir, their parent, "
            "their branch (c or d), the forged document and the branch links for g and i. "
            "Change entries freely before submitting the claim."
        )
        if self.number == 24:
            self.goal += (
                " Portraits a-l: "
                + "Alba, Bruno, Corin, Dara, Esme, Felix, Glen, Hazel, Ivan, Jean, Kit, Lyra"
                + "."
            )
        self.aliases = (
            ("raven", "lark", "wolf", "hare") if not self.v else ("wolf", "hare", "raven", "lark")
        )
        self.commands = [
            "read tapestry",
            "read register",
            "read marriages",
            "read aliases",
            "read law",
            "read status",
            "submit",
        ]
        self.commands += ["read document " + str(i) for i in range(1, 6)]
        self.commands += [
            f"{key} {x}"
            for key, opts in (
                ("heir", "cdghijkl"),
                ("parent", "ghij"),
                ("branch", "cd"),
                ("forgery", "12345"),
                ("link g", "cd"),
                ("link i", "cd"),
            )
            for x in opts
        ]
        self.claim = {}
        self.elder = "dc"[self.v]
        self.children = {"g": "k", "i": "l"}
        self.banned = "hj"[self.v]
        self.dead = "cd"
        self.mundane = "gi"

    def documents(self):
        g, h, i, j = self.aliases
        # Each statement can be checked against any proposed reconstruction.
        docs = [
            (f"{g} and {h} share parents.", lambda m: m["g"] == m["h"]),
            (f"{i} is a sibling of {j}.", lambda m: m["i"] == m["j"]),
            (f"{j} is a child of f.", lambda m: m["j"] == "d"),
            (f"{g} is a child of e.", lambda m: m["g"] == "c"),
            (f"{i} is a sibling of {g}.", lambda m: m["i"] == m["g"]),
        ]
        if self.v:
            docs = [docs[k] for k in (3, 4, 0, 2, 1)]
        return docs

    def heir(self, m):
        for branch in (self.elder, "cd".replace(self.elder, "")):
            for x in (branch, *(y for y in "ghij" if m[y] == branch)):
                if x in self.banned:
                    continue
                if x not in self.dead + self.mundane:
                    return x
                if x in self.children:
                    return self.children[x]

    def solutions(self):
        for pair in combinations("ghij", 2):
            m = {x: "c" if x in pair else "d" for x in "ghij"}
            false = [str(n) for n, (_, check) in enumerate(self.documents(), 1) if not check(m)]
            if len(false) == 1:
                heir = self.heir(m)
                parent = next(x for x, y in self.children.items() if y == heir)
                yield dict(
                    zip(
                        ("heir", "parent", "branch", "forgery", "link g", "link i"),
                        (heir, parent, m[parent], false[0], m["g"], m["i"]),
                    )
                )

    def act(self, a):
        if a == "read tapestry":
            return "Founders a and b had c and d. Each branch couple has two of g,h,i,j. g had k. i had l. No other descendants."
        if a == "read marriages":
            return "c married e. d married f. All children are shared within a couple."
        if a == "read register":
            return f"Older branch: {self.elder}. Births, earliest first: g,h,i,j,k,l."
        if a == "read aliases":
            return "Signatures: " + ", ".join(f"{x}={alias}" for x, alias in zip("ghij", self.aliases))
        if a == "read law":
            return (
                "Only descendants inherit. Older lines come first, parent before offspring, older siblings "
                "before younger. Dead or nonmagical people pass priority to descendants. Expulsion bars "
                "the whole line. Spouses cannot inherit."
            )
        if a == "read status":
            return f"c and d died. {self.banned} expelled. g and i lack magic. All others alive, magical and in good standing."
        if a.startswith("read document"):
            return self.documents()[int(a[-1]) - 1][0]
        if a == "submit":
            (target,) = self.solutions()
            weights = {"heir": 25, "parent": 10, "branch": 15, "forgery": 20, "link g": 15, "link i": 15}
            self.score = sum(w for key, w in weights.items() if self.claim.get(key) == target[key])
            return self.end(
                self.score == 100,
                "The ancestral line glows. Vault opens."
                if self.score == 100
                else "The ancestral chain breaks. Vault remains locked.",
            )
        if a:
            key, x = a.rsplit(" ", 1)
            self.claim[key] = x
        return "Claim: " + str(self.claim)
