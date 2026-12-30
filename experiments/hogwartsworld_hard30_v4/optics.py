"""Use the V3 simulator for all beams, logs, activation and alarms."""

from experiments.hogwartsworld_hard30.optics import Optics as Base


class Optics(Base):
    def possible(self, k, r, c, dr, dc, power, magic, bounces, stock):
        # Trace one color optimistically, allowing unused mirrors in empty cells.
        # This is local guidance, not a simultaneous three-color solver.
        if not magic or power < {"R": 20, "G": 15, "B": 25}[k]:
            return False
        tile = self.board["abcde"[r] + str(c + 1)]
        if tile in "#XRGB":
            return tile == k and (k != "G" or bounces == 2)
        x = "abcde"[r] + str(c + 1)
        tool, angle = self.tools.get(x, ("", None))
        choices = [(tool, angle, stock)]
        if not tool:
            for i, t in enumerate(("mirror", "magic")):
                if stock[i]:
                    left = list(stock)
                    left[i] -= 1
                    choices.extend((t, a, left) for a in ("slash", "back"))
        for t, a, left in choices:
            u, w = dr, dc
            n = bounces
            energy = power
            if t in ("mirror", "magic", "split"):
                if t == "mirror":
                    if self.source == 2:
                        continue
                    energy -= 5
                if t == "split":
                    energy = energy * 45 // 100
                u, w = (-dc, -dr) if a == "slash" else (dc, dr)
                n += 1
            if n > 2:
                continue
            if (
                0 <= r + u < 5
                and 0 <= c + w < 5
                and self.possible(k, r + u, c + w, u, w, energy - 2, magic, n, left)
            ):
                return True
        return False

    def trace(self):
        rays = []
        lit, _, alarm, logs = super().trace(lambda *args: rays.append(args))
        if self.source not in (0, 2):
            return lit, 0, alarm, logs
        progress = dict.fromkeys("RGB", 0)
        stock = self.stock()
        for k, r, c, dr, dc, energy, magic, n in rays:
            if k in lit:
                progress[k] = 18
            elif (r, c) == self.targets[k] and (k != "G" or n == 2):
                progress[k] = 15
            elif self.possible(k, r, c, dr, dc, energy, magic, n, (stock["mirror"], stock["magic"])):
                progress[k] = max(progress[k], min(12, 4 + 4 * n))
        score = self.setup_credit(rays, progress) + sum(progress.values())
        return lit, max(0, score - 20 * alarm), alarm, logs

    def setup_credit(self, rays, progress):
        score = 12 if self.source == 0 else 8
        if (self.source == 2 and rays) or self.tools.get("c2", ("",))[0] == "converter":
            score += 8
        if rays:
            score += 8
        return score

    def act(self, a):
        obs = super().act(a)
        if a == "activate" and len(self.lit) == 3 and not self.finished:
            self.score += 1
        return obs


class NamedOptics(Optics):
    def setup_credit(self, rays, progress):
        # A prism at the entrance blocks conversion or sends a ray into the wall.
        # Removing it must improve the score even before the next test shot.
        entrance = self.tools.get("c2", ("",))[0]
        if entrance == "prism":
            return 0
        score = 12 if self.source == 0 else 8
        if self.source == 0 and entrance == "converter":
            score += 8
        # Independent ray checks are guidance, not a joint feasibility proof.
        if all(progress.values()):
            score += 8
        return score
