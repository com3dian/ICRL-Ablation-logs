"""Cardinal ray tracing with finite inventory. The grid is public, physics is discoverable."""

from experiments.hogwartsworld_hard10.base import World


class Optics(World):
    # Rows a-e, columns 1-5. A socket is an unoccupied cell, including the first lit cell.
    sources = (
        ("white", 110, False),
        ("red", 120, False),
        ("white", 80, True),
        ("blue", 60, True),
        ("gold", 150, True),
    )

    def setup(self):
        self.labels = ("abcde", "cdaeb")[self.v]
        grid = ("R....", ".#.X.", "S....", "G....", "#...B")
        if self.v:
            grid = grid[::-1]
        self.board = {f"{r}{i}": x for r, row in zip("abcde", grid) for i, x in enumerate(row, 1)}
        self.goal = (
            "Illuminate all three crystals together, avoid X and open the door. Source S at c1 "
            "fires east. Grid rows a-e, columns 1-5. # blocks. Only c1 and c2 are outside darkness. "
            "Thresholds R20 G15 B25. Inspect the bench and test shots. Grid:\n" + "\n".join(grid)
        )
        if self.number == 28:
            self.goal += "\nSources: " + ", ".join(
                x + " " + name
                for x, name in zip(
                    self.labels, ("Lumos", "Incendio", "Hand of Glory", "Moonstone", "Phoenix Flame")
                )
            )
        self.commands = ["read bench", "read magic", "activate", "open", "inventory"] + [
            "source " + x for x in self.labels
        ]
        self.limits = {
            "mirror": 3,
            "magic": 1,
            "prism": 1,
            "split": 2,
            "lens": 1,
            "converter": 1,
            "filter": 1,
        }
        for cell, tile in self.board.items():
            if tile != ".":
                continue
            for tool in self.limits:
                if tool in ("mirror", "magic", "split"):
                    self.commands.extend([f"{tool} {angle} {cell}" for angle in ("slash", "back")])
                else:
                    self.commands.append(f"{tool} {cell}")
            self.commands += ["remove " + cell, "rotate " + cell]
        self.tools = {}
        self.source = None
        self.lit = set()

    def stock(self):
        return {k: n - sum(t == k for t, _ in self.tools.values()) for k, n in self.limits.items()}

    def trace(self):
        color, energy, penetrates = self.sources[self.source]
        beams = [(2, 0, 0, 1, color, energy, penetrates, 0)]
        hits = {}
        logs = []
        seen = set()
        boosted = False
        alarm = False
        while beams:
            r, c, dr, dc, color, energy, magic, bounces = beams.pop()
            r += dr
            c += dc
            if not (0 <= r < 5 and 0 <= c < 5):
                continue
            x = "abcde"[r] + str(c + 1)
            energy -= 2 + int(color == "gold") * 3
            if energy <= 0 or (x != "c2" and not magic):
                logs.append(x + " beam fades")
                continue
            tile = self.board[x]
            if tile == "#":
                logs.append(x + " blocked")
                continue
            if tile == "X":
                alarm = True
                break
            if tile in "RGB":
                logs.append(f"{x} {color} {energy} at {tile}, reflections {bounces}")
                if color == {"R": "red", "G": "green", "B": "blue"}[tile] and (
                    tile != "G" or bounces == 2
                ):
                    hits[tile] = max(energy, hits.get(tile, 0))
                continue
            tool, angle = self.tools.get(x, ("", None))
            if tool:
                logs.append(f"{x} {tool} {color} {energy}")
            if tool == "prism" and color == "white":
                sign = -1 if self.v else 1
                for hue, u, w in (
                    ("red", -dc * sign, dr * sign),
                    ("green", dr, dc),
                    ("blue", dc * sign, -dr * sign),
                ):
                    beams.append((r, c, u, w, hue, energy // 3, magic, 0))
                continue
            if tool in ("mirror", "magic", "split"):
                if tool == "split":
                    energy = energy * 45 // 100
                    beams.append((r, c, dr, dc, color, energy, magic, bounces))
                if tool == "mirror":
                    energy -= 5
                    if self.source == 2:
                        magic = False
                dr, dc = (-dc, -dr) if angle == "slash" else (dc, dr)
                bounces += 1
            if tool == "converter":
                magic = True
            if tool == "lens" and not boosted:
                if self.source == 1:
                    logs.append("Lens cracks under fire")
                    continue
                boosted = True
                energy += 45 if self.source == 3 else 30
            if tool == "filter":
                if color not in ("white", "gold", "blue"):
                    continue
                color = "blue"
            if color in ("red", "blue"):
                if (x, "blue" if color == "red" else "red") in seen:
                    alarm = True
                    break
                seen.add((x, color))
            beams.append((r, c, dr, dc, color, energy, magic, bounces))
        self.lit = {k for k, t in zip("RGB", (20, 15, 25)) if hits.get(k, 0) >= t}
        self.score = 20 * len(self.lit) + 20 * (len(self.lit) == 3)
        if alarm:
            return self.end(False, "Sensor alarm. Door locked.")
        return " | ".join(logs) + f" Active: {sorted(self.lit)}. Sensors quiet."

    def act(self, a):
        if a == "read bench":
            return (
                "Place by tool and coordinate. Back mirror turns east south or north west. Slash "
                "turns east north or south west. Prism splits white into equal thirds: green straight, "
                + ("red right, blue left." if self.v else "red left, blue right.")
                + " Each cell costs 2, ordinary mirrors 5 extra. Splitters send 45% straight and 45% reflected."
            )
        if a == "read magic":
            return (
                "Convert before darkness. The hand loses penetration at ordinary mirrors. Green needs "
                "exactly two reflections after splitting. Crossing red and blue trips alarm. "
                "Lens boosts once. Filter passes blue and shifts white or gold to blue."
            )
        if a == "inventory":
            return str(self.stock())
        if a == "activate" and self.source is not None:
            return self.trace()
        if a == "open":
            if len(self.lit) == 3:
                return self.end(True, "All three crystals shine. Door opens safely.")
            return "Dark sockets remain."
        if a.startswith("source "):
            self.source = self.labels.index(a[-1])
            msg = f"Source emits {self.sources[self.source][0]} at power {self.sources[self.source][1]}."
        elif a and a != "activate":
            tool, *_, cell = a.split()
            if tool == "remove":
                self.tools.pop(cell, None)
            elif tool == "rotate":
                if cell not in self.tools or not self.tools[cell][1]:
                    return "No mirror to rotate."
                old, angle = self.tools[cell]
                self.tools[cell] = (old, "back" if angle == "slash" else "slash")
            elif cell in self.tools or not self.stock()[tool]:
                return "Occupied or exhausted."
            else:
                self.tools[cell] = (tool, a.split()[1] if len(a.split()) == 3 else None)
            msg = f"{cell}: {self.tools.get(cell, 'empty')}"
        else:
            return "Select a source."
        self.lit.clear()
        self.score = 0
        return msg + " Re-fire after adjustment."
