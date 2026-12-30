from itertools import combinations
from typing import ClassVar

from experiments.hogwartsworld_hard30.family import Tapestry as Base


class Tapestry(Base):
    weights: ClassVar = {
        "heir": 20,
        "parent": 10,
        "branch": 10,
        "forgery": 20,
        "link g": 10,
        "link i": 10,
    }

    def setup(self):
        super().setup()
        self.goal = (
            self.goal.replace("Four branch links for g-j", "Six branch links for g-l")
            .replace("1-5", "1-7")
            .replace("a-l", "a-o")
            .replace("Kit, Lyra", "Kit, Lyra, Mara, Noel, Oona")
        )
        self.aliases += ("owl", "deer")
        self.children = {"g": "m", "i": "n", "k": "o"}
        self.mundane = "gik"
        self.banned = "h"
        self.commands = [a for a in self.commands if not a.startswith(("heir ", "parent "))]
        self.commands.extend(
            ["heir " + x for x in "cdghijklmno"]
            + ["parent " + x for x in "ghijkl"]
            + ["read document 6", "read document 7", "forgery 6", "forgery 7"]
        )
        (self.target,) = self.solutions()

    def documents(self):
        # A pair of descendants, or a descendant and a known branch.
        specs = (
            ("hk", True),
            ("hj", False),
            ("hl", True),
            ("jk", True),
            ("jc", True),
            ("kc", True),
            ("gh", False),
        )
        if self.v:
            specs = (
                ("hl", True),
                ("gd", True),
                ("lc", True),
                ("il", False),
                ("gl", False),
                ("ki", True),
                ("gh", False),
            )
        names = dict(zip("ghijkl", self.aliases))
        for (x, y), same in specs:
            if y in "cd":
                text = f"{names[x]} belongs to branch {y}."
            else:
                text = f"{names[x]} and {names[y]} belong to " + (
                    "the same branch." if same else "different branches."
                )
            yield text, lambda m, x=x, y=y, same=same: (m[x] == m.get(y, y)) == same

    def solutions(self):
        for group in combinations("ghijkl", 3):
            m = {x: "c" if x in group else "d" for x in "ghijkl"}
            lies = [str(i) for i, (_, check) in enumerate(self.documents(), 1) if not check(m)]
            if len(lies) != 1:
                continue
            for branch in (self.elder, "cd".replace(self.elder, "")):
                parent = next((x for x in m if m[x] == branch and x != self.banned), None)
                if parent:
                    yield dict(
                        zip(
                            self.weights,
                            (self.children[parent], parent, branch, lies[0], m["g"], m["i"]),
                        )
                    )
                    break

    def act(self, a):
        if a == "read tapestry":
            return "Founders a and b had c and d. Each branch couple has three of g-l. g had m, i had n, k had o. No other descendants."
        if a == "read register":
            return f"Older branch: {self.elder}. Births, earliest first: g,h,i,j,k,l,m,n,o."
        if a == "read status":
            return f"c and d died. {self.banned} expelled. g,i,k lack magic. All others alive, magical and in good standing."
        if a == "read aliases":
            return "Signatures: " + ", ".join(
                f"{x}={alias}" for x, alias in zip("ghijkl", self.aliases)
            )
        if a.startswith("read document"):
            return list(self.documents())[int(a[-1]) - 1][0]
        if a == "submit":
            ok = self.claim == self.target
            return self.end(ok, "Vault opens." if ok else "The ancestral chain breaks.")
        obs = super().act(a)
        self.score = sum(w for k, w in self.weights.items() if self.claim.get(k) == self.target[k])
        return obs
