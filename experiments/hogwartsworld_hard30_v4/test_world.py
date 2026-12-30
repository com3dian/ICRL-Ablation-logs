"""Deterministic checks using the same public action strings as the runner."""

import unittest
from itertools import combinations, permutations, product
from random import Random

from experiments.hogwartsworld_hard30 import make as legacy

from . import make
from .audit import paths


def route(n, v=0):
    return list(paths(v))[n - 1]


def play(w, actions):
    return [w.step(a)[1].reward for a in actions]


class Protocol(unittest.TestCase):
    def test_solutions_reset_and_deltas(self):
        for v in (0, 1):
            for i, path in enumerate(paths(v), 1):
                with self.subTest(v=v, task=i):
                    w = make(i, v)
                    self.assertLessEqual(len(path), 15)
                    initial = w.reset()
                    trace = []
                    for a in path:
                        self.assertIn(a, w.commands)
                        before = w.score
                        obs, s = w.step(a)
                        trace.append((obs, s))
                        self.assertEqual(s.reward, w.score - before)
                        self.assertTrue(0 <= s.score <= 100)
                        self.assertEqual(w.success, w.score == 100)
                    self.assertTrue(w.success)
                    self.assertEqual(initial, w.reset())
                    self.assertEqual(trace, [w.step(a) for a in path])
                    if i <= 11:
                        old = legacy(i, v)
                        self.assertEqual(initial, old.reset())
                        self.assertEqual(trace, [old.step(a) for a in path])

    def test_pairs_and_unexpected_actions(self):
        rng = Random(72)
        for v in (0, 1):
            for i in range(12, 31):
                w = make(i, v)
                pair = make(i + 1, v) if i in (16, 21, 24, 28) else None
                if pair:
                    self.assertTrue(w.goal.startswith(pair.goal))
                    self.assertNotEqual(w.goal, pair.goal)
                    self.assertEqual(w.commands, pair.commands)
                for _ in range(12):
                    w.reset()
                    if pair:
                        pair.reset()
                    while not w.finished:
                        a = rng.choice(w.commands + ["invalid"])
                        result = w.step(a)
                        self.assertTrue(0 <= w.score <= 100)
                        self.assertEqual(w.success, w.score == 100)
                        if pair:
                            self.assertEqual(result, pair.step(a))


class Guidance(unittest.TestCase):
    def test_early_maturity(self):
        for v in (0, 1):
            w = make(12, v)
            rewards = play(w, route(12, v)[:4] + ["dusk"] * 2)
            self.assertTrue(w.finished and not w.success)
            self.assertLess(rewards[-1], 0)

    def test_ballots(self):
        for i in (13, 18, 20):
            w = make(i)
            play(w, route(i)[-3:-1])
            score = w.score
            self.assertEqual(sum(play(w, ["undo", route(i)[-2]])), 0)
            self.assertEqual(score, w.score)
        w = make(18)
        self.assertEqual(play(w, ["rank a", "undo", "rank f"]), [10, -10, 25])
        for v in (0, 1):
            w = make(20, v)
            for k in (1, 2):
                for cols in combinations(range(3), k):
                    top = sorted(w.rows, key=lambda x: sum(w.rows[x][j] for j in cols))[:3]
                    self.assertNotEqual(set(top), set(w.top()))
            play(w, ["measure a1 in x"] * 3)
            self.assertIn("spent", w.step("measure a2 in x")[0])

    def test_greenhouse(self):
        w = make(14)
        self.assertEqual(play(w, ["disable a", "restore a"]), [0, 0])
        self.assertGreater(w.step("repair a")[1].reward, 0)
        self.assertEqual(play(w, ["repair a", "simulate", "simulate"]), [0] * 3)
        play(w, ["repair b", "repair c", "repair e", "submit"])
        self.assertEqual(w.fixed, set("abc"))
        self.assertFalse(w.success)

    def test_stairs(self):
        w = make(15)
        exits = w.doors()
        self.assertEqual(play(w, ["inspect stairs", "inventory", "wait", "reveal"]), [0] * 4)
        self.assertEqual(w.doors(), exits)
        self.assertEqual(play(w, ["take left", "collect", "collect"]), [6, 14, 0])

    def test_wands(self):
        for v in (0, 1):
            w = make(17, v)
            fits = [
                p for p in permutations(w.labels) if all(w.compatible(n, x) for n, x in enumerate(p, 1))
            ]
            self.assertEqual(len(fits), 20)
            self.assertEqual(sum(not w.interference(p) for p in fits), 1)
            self.assertEqual(sum(play(w, ["give a to 1", "test 1", "release 1"])), 0)

    def test_phoenix(self):
        scores = [make(19).step("feed " + x)[1].reward for x in make(19).food]
        self.assertLess(scores[0], scores[2])
        w = make(19)
        play(w, ["feed seeds", "cast rebirth"])
        self.assertEqual(sum(play(w, ["feed berries", "feed seeds"])), 0)

    def test_mission(self):
        for v in (0, 1):
            w = make(22, v)
            self.assertEqual(play(w, route(22, v))[:2], [10, 10])
            w.reset()
            self.assertEqual(w.step("drink " + w.labels[4])[1].reward, 0)
            w.reset()
            rewards = play(w, ["drink " + w.labels[i] for i in (1, 3)])
            self.assertLess(rewards[-1], 0)
            self.assertFalse(w.can_finish(13))

    def test_hidden_fittings_and_claims(self):
        for v in (0, 1):
            w = make(23, v)
            self.assertEqual(play(w, ["fit copper", "open casing"]), [0, 0])
            self.assertTrue(w.finished)
            w = make(25, v)
            self.assertEqual(len(list(w.solutions())), 1)
            x = w.target["link g"]
            self.assertEqual(
                play(w, ["link g " + x, "link g " + x, "link g " + "cd".replace(x, "")]), [10, 0, -10]
            )

    def test_network_and_broom(self):
        self.assertEqual(play(make(26), ["absorb 30 a", "release 30 b"]), [6, 6])
        for v in (0, 1):
            w = make(27, v)
            wins = 0
            for parts in product(*(range(len(opts)) for opts in w.components)):
                for n in range(3):
                    for mods in combinations(w.charms, n):
                        wins += w.quality(w.performance(v, parts, set(mods))) == 90
            self.assertEqual(wins, 23)
            play(w, route(27, v)[:5] + ["install pine"])
            obs, _ = w.step("full course")
            self.assertIn("Failed:", obs)
            self.assertFalse(any(x.isdigit() for x in obs))
            self.assertFalse(w.finished)

    def test_optics_same_physics(self):
        rng = Random(72)
        for v in (0, 1):
            w = make(28, v)
            old = legacy(28, v)
            for i, expected in enumerate((12, 0, 8, 0, 0)):
                w.reset()
                self.assertEqual(w.step("source " + w.labels[i])[1].score, expected)
            path = route(28, v)
            for _ in range(60):
                w.reset()
                old.reset()
                for a in path[: rng.randrange(3, 10)] + rng.choices(w.commands, k=4) + ["activate"]:
                    self.assertEqual(w.step(a)[0], old.step(a)[0])
                    self.assertEqual(w.lit, old.lit)
                    self.assertEqual(w.finished, old.finished)
                    if w.finished:
                        break

    def test_device(self):
        for v in (0, 1):
            w = make(30, v)
            self.assertEqual(w.step("energy 3")[1].reward, 0)
            w.reset()
            path = route(30, v)
            rewards = play(w, path)
            for i, a in enumerate(path):
                if a == "cool":
                    self.assertGreater(rewards[i], 0)
            w.reset()
            play(w, ["inspect"] * 3 + path[:4])
            fast = w.score
            w.reset()
            play(
                w,
                ["inspect"] * 3
                + [
                    "energy 4",
                    "crystal white" if v else "crystal red",
                    "rotate ccw" if v else "rotate cw",
                    path[3],
                ],
            )
            self.assertLess(w.score, fast)
