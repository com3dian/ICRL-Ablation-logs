"""Protocol invariants and regression tests for all supported instances."""

import copy
import random
import unittest
from itertools import product

from . import TASKS, make
from .audit import lock_distance, paths, replay, ritual_solutions


def run(number, actions, variation=0):
    world = make(number, variation)
    for action in actions:
        obs, state = world.step(action)
    return obs, state


def shortest(world, key, actions, lower_bound=lambda w: 0):
    """Breadth-first search through actual step(), merging equivalent states."""
    seen = {key(world)}
    queue = [world]
    for w in queue:
        if w.steps + lower_bound(w) > 15:
            continue
        for action in actions(w):
            nxt = copy.copy(w)
            for attr, value in vars(w).items():
                if isinstance(value, (set, list, dict)):
                    setattr(nxt, attr, value.copy())
            nxt.step(action)
            if nxt.success:
                return nxt.steps
            if not nxt.finished and key(nxt) not in seen:
                seen.add(key(nxt))
                queue.append(nxt)


class Hard10(unittest.TestCase):
    def test_rounds(self):
        for v in range(2):
            for i, path in enumerate(paths(v), 1):
                with self.subTest(v=v, task=i):
                    world = make(i, v)
                    initial = world.reset()
                    trace = list(replay(world, path))
                    self.assertEqual(sum(s.reward for _, _, s in trace), 100)
                    self.assertTrue(trace[-1][2].success)
                    self.assertTrue(all(not s.finished for _, _, s in trace[:-1]))
                    with self.assertRaises(RuntimeError):
                        world.step(path[0])
                    self.assertEqual(initial, world.reset())
                    self.assertEqual(trace, list(replay(world, path)))
                    self.assertEqual(trace, list(replay(make(i, v + 2), path)))
                    self.assertFalse(run(i, path[:-1], v)[1].success)

    def test_all_commands(self):
        rng = random.Random(23)
        for task, v in product(TASKS, range(2)):
            w = make(task, v)
            for cmd in w.commands + ["nonsense"]:
                w.reset()
                while not w.finished:
                    obs, state = w.step(cmd if not w.steps else rng.choice(w.commands))
                    self.assertTrue(obs)
                    self.assertTrue(0 <= state.score <= 100)
                    self.assertEqual(state.success, state.score == 100)
                    self.assertLessEqual(w.steps, 15)

    def test_potion(self):
        path = next(paths(1))
        path.remove("add unicorn hair")
        obs, state = run(1, path, 1)
        self.assertIn("scarred", obs)
        self.assertEqual(state.score, 60)

    def test_seedling(self):
        path = list(paths(0))[1]
        path[0] = "add fertilizer"
        obs, state = run(2, path)
        self.assertIn("damaged", obs)
        self.assertFalse(state.success)

    def test_horcrux(self):
        w = make(3)
        w.step("revelio mirror")
        self.assertIn("smoke", w.step("revelio doll")[0])
        w.step("clean wand")
        self.assertIn("No smoke", w.step("revelio doll")[0])
        w.step("offer flower ring")
        self.assertIn("Already wilted", w.step("offer flower mirror")[0])
        for a in ["select box", "select watch", "select doll", "destroy together"]:
            obs, state = w.step(a)
            self.assertEqual(state.reward, 0)
        self.assertTrue(state.finished)
        self.assertNotIn("doll", obs)

    def test_identify_from_observations_across_resets(self):
        for v in range(2):
            w = make(3, v)
            names = [cmd[7:] for cmd in w.commands if cmd.startswith("select ")]
            targets = []
            for name in names:
                w.reset()
                if all(
                    w.step(test + " " + name)[0].startswith(sign)
                    for test, sign in [
                        ("revelio", "Black smoke"),
                        ("communicate", "A voice"),
                        ("reducto", "It resists"),
                        ("offer flower", "The flower wilts"),
                    ]
                ):
                    targets.append(name)
            self.assertEqual(len(targets), 3)
            list(replay(w, ["select " + name for name in targets] + ["destroy together"]))

    def test_infer_treatment_from_tests(self):
        for v in range(2):
            w = make(5, v)
            guide = w.step("read antidote handbook")[0]
            priority = guide.split(": ")[1].split(".")[0].split(" > ")
            pairs = w.step("perform aura test")[0].split(": ")[1].split(", ")
            odd = w.step("perform crystal test")[0].split(": ")[1].split(", ")
            toxins = [a if a in odd else b for a, b in pairs]
            for x in sorted(toxins, key=priority.index):
                w.step("administer antidote " + x)
            for _ in range(3):
                w.step("wait 10 minutes")
            self.assertTrue(w.step("discharge student")[1].success)

    def test_lock(self):
        for v in range(2):
            w = make(4, v)
            self.assertIn(lock_distance(w), range(8, 13))
            self.assertIsNone(lock_distance(w, True))
            self.assertTrue(any(s.reward < 0 for _, _, s in replay(w, list(paths(v))[3])))

    def test_temporary_relief(self):
        _obs, state = run(
            5, ["cast stabilization charm"] + ["wait 10 minutes"] * 3 + ["discharge student"]
        )
        self.assertFalse(state.success)
        self.assertEqual(state.score, 0)
        path = list(paths(0))[4]
        path[4], path[5] = path[5], path[4]
        self.assertFalse(run(5, path)[1].success)

    def test_maze(self):
        for v in range(2):
            w = make(6, v)
            length = shortest(w, lambda s: (s.pos, frozenset(s.bag)), lambda s: s.commands)
            self.assertIn(length, range(12, 15))

    def test_repair(self):
        for v in range(2):
            path = list(paths(v))[6][1:]
            self.assertIn(len(path), range(13, 16))
            self.assertTrue(run(7, path, v)[1].success)
            path.remove("replace crystal")
            self.assertFalse(run(7, path, v)[1].success)
        self.assertIn("shattered", run(7, ["replace core", "repair hourglass", "replace crystal"])[0])

    def test_feeding(self):
        for v in range(2):
            w = make(8, v)
            # Enumerate meal allocations independently of feasible within-period ordering.
            options = []
            for animal, foods in w.diets.items():
                pairs = []
                for am, pm in product(foods, repeat=2):
                    w.meals[animal] = {"morning": am, "evening": pm}
                    if w.healthy(animal):
                        pairs.append((am, pm))
                options.append(pairs)
            count = 0
            for plan in product(*options):
                foods = sum(plan, ())
                count += all(foods.count(x) == n for x, n in w.stock.items())
            self.assertIn(count, range(1, 4))
            path = list(paths(v))[7]
            path[0], path[1] = path[1], path[0]
            trace = [w.reset()] + [w.step(a) for a in path]
            self.assertTrue(all(s.reward == 0 for _, s in trace[1:-1]))
            self.assertEqual(trace[-1][1].score, 60)

    def test_ritual(self):
        for v in range(2):
            w = make(9, v)
            self.assertEqual(list(ritual_solutions(w)), [w.order])
            path = list(paths(v))[8]
            path.insert(-1, "swap 1 2")
            self.assertEqual(run(9, path, v)[1].score, 60)

    def test_patrol(self):
        def key(w):
            return (
                w.steps,
                w.pos,
                tuple(w.phases),
                w.unlocked,
                w.book,
                getattr(w, "taken", None),
                tuple(sorted(w.used.items())),
                getattr(w, "diverted", None),
            )

        def bound(w):
            if w.book:
                return (0, 1, 2, 2, 3, 4, 5)[w.pos]
            # Distance to archive plus pickup, return and (if necessary) unlock.
            return (5, 4, 3, 3, 2, 1, 0)[w.pos] + 6 + int(not w.unlocked)

        def actions(w):
            yield "wait"
            for p in w.links[w.pos]:
                yield "move to " + w.rooms[p]
            if w.pos == 5:
                yield "unlock gate"
            if w.pos == 6:
                yield "take manuscript"
            if w.steps + bound(w) < 15:
                yield from (x for x in w.gear if x not in w.used)
                if "stone" not in w.used:
                    yield from ("distract " + x for x in w.guards)

        for v in range(2):
            self.assertIn(shortest(make(10, v), key, actions, bound), range(13, 16))
