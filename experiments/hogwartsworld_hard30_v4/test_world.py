"""Deterministic checks using the same public action strings as the runner."""

import unittest
from itertools import combinations, permutations, product
from random import Random

from experiments.hogwartsworld_hard30 import make as legacy

from . import SCORER_OVERRIDES, make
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
                    if i <= 11 and i not in (4, 6, 10):
                        old = legacy(i, v)
                        self.assertEqual(initial, old.reset())
                        self.assertEqual(trace, [old.step(a) for a in path])

    def test_policy_solutions(self):
        for v in (0, 1):
            for i, path in enumerate(paths(v), 1):
                for policy in SCORER_OVERRIDES:
                    with self.subTest(v=v, task=i, policy=policy):
                        w = make(i, v, policy=policy)
                        self.assertEqual(sum(play(w, path)), 100)
                        self.assertTrue(w.success)

    def test_pairs_and_unexpected_actions(self):
        rng = Random(72)
        for v in (0, 1):
            for i in range(1, 31):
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
                        self.assertTrue((-160 if i in (10, 16, 17, 19, 20, 23, 27, 28, 29, 30) else 0) <= w.score <= 100)
                        self.assertEqual(w.success, w.score == 100)
                        if pair:
                            other = pair.step(a)
                            if i == 21:
                                self.assertEqual(result[0], other[0])
                                self.assertEqual((w.success, w.finished), (pair.success, pair.finished))
                            else:
                                self.assertEqual(result, other)


class Guidance(unittest.TestCase):
    def test_lock_distances_and_resume(self):
        for v, initial in enumerate((12, 9)):
            w = make(4, v)
            self.assertEqual(w.start_distance, initial)
            self.assertEqual(len(w.distances), 240)
            for state, distance in w.distances.items():
                neighbors = [w.transition(state, i) for i in range(-1, 6)]
                expected = 1 if not state[0] else 1 + min(w.distances[n] for n in neighbors)
                self.assertEqual(distance, expected)
            for version in ("", "_1", "_2", "_3"):
                old = make(4, v, policy="hogwarts_hard30_delta_v4" + version)
                original = legacy(4, v)
                for action in route(4, v):
                    self.assertEqual(old.step(action), original.step(action))
        self.assertEqual(play(make(4), route(4)), [8] * 11 + [12])

    def test_maze_navigation_and_resume(self):
        for v in (0, 1):
            w = make(6, v)
            path = route(6, v)
            self.assertEqual(w.start_distance, 14)
            self.assertEqual(play(w, path), [4, 4, 12, 4, 4, 12, 4, 4, 4, 4, 12, 4, 4, 24])
            w.reset()
            self.assertEqual(play(w, ["move north", "inventory"]), [0, 0])
            play(w, path[:3])
            self.assertEqual(play(w, ["pick up red"]), [0])
            play(w, path[3:8])
            self.assertEqual(play(w, ["move north"]), [-4])
            for version in ("", "_1", "_2", "_3", "_4"):
                old = make(6, v, policy="hogwarts_hard30_delta_v4" + version)
                original = legacy(6, v)
                for action in path:
                    self.assertEqual(old.step(action), original.step(action))

    def test_library_timing_and_resume(self):
        for v in (0, 1):
            w = make(10, v)
            path = route(10, v)
            self.assertEqual(w.remaining, len(path))
            rewards = play(w, path)
            self.assertEqual(rewards[-5:-1], [5] * 4)
            self.assertEqual(rewards.count(2), 2 + v)
            self.assertEqual(sum(rewards), 100)
            w.reset()
            self.assertEqual(w.step("wear cloak")[1].reward, 2 if v else -10)
            for version in ("", "_1", "_2", "_3", "_4", "_5"):
                old = make(10, v, policy="hogwarts_hard30_delta_v4" + version)
                original = legacy(10, v)
                for action in path:
                    self.assertEqual(old.step(action), original.step(action))

        w = make(10)
        actions = ["freeze time", "wear cloak", "move to hallway", "move to east",
                   "distract cat", "move to reading", "move to gate"]
        self.assertEqual(play(w, actions), [-10, 0, 5, 5, 0, 10, -20])
        self.assertTrue(w.finished)
        w.reset()
        self.assertEqual(w.step("move to hallway")[1].reward, 5)

    def test_early_maturity(self):
        for v in (0, 1):
            w = make(12, v)
            rewards = play(w, route(12, v)[:4] + ["dusk"] * 2)
            self.assertTrue(w.finished and not w.success)
            self.assertLess(rewards[-1], 0)

    def test_unicorn_swap_and_correction(self):
        for v in (0, 1):
            w = make(13, v)
            order = w.labels
            prefix = ["rank " + x for x in order[:5]]
            swap = ["rank " + order[i] for i in (6, 5, 7)]
            self.assertEqual(play(w, prefix + swap), [10] * 5 + [-5, -5, 10])
            self.assertEqual(w.score, 50)
            self.assertEqual(play(w, ["undo"] * 3), [-10, 5, 5])
            self.assertEqual(play(w, ["rank " + x for x in order[5:]] + ["submit"]), [10, 10, 10, 20])
            old = make(13, v, original_scoring=True)
            self.assertEqual(sum(play(old, prefix + swap + ["submit"])), 81)

    def test_named_optics_entrance(self):
        for v in (0, 1):
            w = make(28, v, policy="hogwarts_hard30_delta_v4_11")
            trap = ["source " + w.labels[2], "prism c2", "activate", "remove c2"]
            self.assertEqual(play(w, trap), [8, -8, 0, 8])
            self.assertEqual(play(make(29, v, policy="hogwarts_hard30_delta_v4_11"), trap), [8, 16, 0, -16])
            self.assertEqual(play(make(28, v, original_scoring=True), trap), [8, 16, 0, -16])
            w.reset()
            self.assertEqual(play(w, ["source " + w.labels[0], "converter c2", "prism c3"]), [12, 8, 20])

    def test_lifespan_evidence_and_rank(self):
        for v in (0, 1):
            w = make(18, v)
            x, y, z = w.top()
            files = ["remains", "registry", "medical", "medical", "temporal", "witness", "witness"]
            self.assertEqual(play(w, [f"{op} {x}" for op in files]), [2, 0, 0, 0, 0, 3, 0])
            self.assertEqual(play(w, ["rank " + x, "rank " + z, "undo"]), [20, -5, 5])
            w.reset()
            self.assertEqual(play(w, ["registry " + label for label in w.labels]), [2] * 7 + [1])
            w.reset()
            self.assertEqual(play(w, ["rank " + label for label in (x, z, y)] + ["submit"]), [20, -5, -5, 0])
            w.reset()
            self.assertEqual(play(w, ["rank " + label for label in w.top()] + ["submit"]), [20, 20, 20, 40])

    def test_named_mission_stages(self):
        for v in (0, 1):
            path = route(21, v)
            w = make(21, v, limit=len(path))
            self.assertEqual(play(w, path), [0, 0, 10, 15, 0, 15, 0, 0, 15, 15, 0, 15, 15])
            self.assertTrue(w.success)
            w.reset()
            self.assertEqual(play(w, ["read notes", "wait"]), [0, 0])
            timeout = make(21, v, limit=4)
            self.assertEqual(play(timeout, path[:4]), [0, 0, 10, -5])
            self.assertTrue(timeout.finished)

        # Round 1 of V4.2. Early strength used to freeze all later rewards.
        w = make(21)
        actions = ["read inscription", "drink a", "enter tunnel", "drink b", "drink c",
                   "pass guardian", "drink d", "cross curse", "lift gate"]
        self.assertEqual(play(w, actions), [0, 0, 10, 0, 0, 15, 0, 15, -20])
        self.assertEqual(w.score, 20)
        w.reset()
        self.assertEqual(play(w, actions[:4] + ["pass guardian"]), [0, 0, 10, 0, -10])
        self.assertEqual(w.score, 0)

    def test_mission_viable_milestones(self):
        for v in (0, 1):
            w = make(21, v, policy="hogwarts_hard30_delta_v4_2")
            self.assertEqual(play(w, route(21, v)), [3, 3, 5, 5, 3, 5, 20, 15, 10, 10, 3, 5, 13])
            old = make(21, v, policy="hogwarts_hard30_delta_v4_1")
            self.assertEqual(play(old, route(21, v))[:2], [10, 10])
        w = make(21, policy="hogwarts_hard30_delta_v4_2")
        play(w, ["drink a", "enter tunnel", "drink b", "wait", "pass guardian", "drink d", "cross curse"])
        self.assertEqual(w.score, 24)
        self.assertEqual(play(w, ["drink c", "drink f"]), [-9, 0])
        self.assertEqual(w.score, 15)
        w = make(21, 1, policy="hogwarts_hard30_delta_v4_2")
        self.assertEqual(play(w, ["drink c", "enter tunnel", "drink f"]), [3, -3, 0])
        self.assertFalse(w.viable)

    def test_ballots(self):
        for i in (13, 18, 20):
            w = make(i)
            play(w, route(i)[-3:-1])
            score = w.score
            self.assertEqual(sum(play(w, ["undo", route(i)[-2]])), 0)
            self.assertEqual(score, w.score)
        w = make(18, policy="hogwarts_hard30_delta_v4_1")
        self.assertEqual(play(w, ["rank a", "undo", "rank f"]), [10, -10, 25])
        for v in (0, 1):
            w = make(20, v)
            for k in (1, 2):
                for cols in combinations(range(3), k):
                    top = sorted(w.rows, key=lambda x: sum(w.rows[x][j] for j in cols))[:3]
                    self.assertNotEqual(set(top), set(w.top()))
            play(w, ["measure a1 in x"] * 3)
            self.assertIn("spent", w.step("measure a2 in x")[0])

    def test_sampling_credit(self):
        w = make(20)
        self.assertEqual(play(w, ["rank a", "rank d", "rank f", "submit"]), [-5, -5, 20, -10])
        w.reset()
        self.assertEqual(play(w, ["rank b", "undo", "rank d", "undo"]), [-10, 10, 20, -20])
        w.reset()
        self.assertEqual(play(w, ["calibrate x", "calibrate x", "calibrate y"]), [2, 0, 2])
        actions = ["measure a1 in x", "measure a1 in y", "measure a2 in x",
                   "measure a2 in x", "measure a3 in x"]
        history = [{"steps": []}]
        for action, expected in zip(actions, [2, 0, 2, 0, 0]):
            obs, state = w.step(action)
            self.assertEqual(state.reward, expected)
            history[0]["steps"].append({"action": action, "observation": obs})
        w.reset()
        w.restore_history(history)
        self.assertEqual(play(w, ["measure a3 in x", "measure a1 in x", "measure a2 in x"]), [4, 2, 6])
        w.reset()
        self.assertEqual(play(w, ["measure a1 in x", "measure a2 in x", "measure a3 in x"]), [2, 2, 8])
        for version in ("", "_1", "_2", "_3", "_4", "_5", "_6", "_7", "_8"):
            old = make(20, policy="hogwarts_hard30_delta_v4" + version)
            self.assertEqual(play(old, ["calibrate x", "measure a1 in x", "rank a"]), [0, 0, 10])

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

    def test_global_wand_rewards(self):
        for v in (0, 1):
            for i in (16, 17):
                w = make(i, v)
                a, b, c, d, e, f = w.labels
                self.assertEqual(play(w, [f"give {b} to 1", "test 1", "release 1"]), [10, 3, -13])
                self.assertEqual(play(w, [f"give {a} to 1", "test 1", "release 1"]), [-5, 0, 5])
                self.assertEqual(play(w, [f"give {d} to 1", "release 1"]), [-10, 10])
                w.reset()
                probe = "probe pair 1 2"
                play(w, [f"give {a} to 1", f"give {b} to 2"])
                self.assertEqual(play(w, [probe, probe]), [2, 0])
                play(w, ["release 1", "release 2", f"give {b} to 1", f"give {a} to 2"])
                self.assertEqual(play(w, [probe]), [0])
                w.reset()
                self.assertFalse(w.discovered)
                for version in ("", "_1", "_2", "_3", "_4", "_5", "_6"):
                    old = make(i, v, policy="hogwarts_hard30_delta_v4" + version)
                    self.assertEqual(play(old, [f"give {a} to 1", "test 1"]), [7, 2])

    def test_phoenix(self):
        life = ["feed seeds", "home forest", "cast rebirth", "advance"]
        for version in ("", "_1", "_2", "_3", "_4", "_5", "_6", "_7"):
            old = make(19, policy="hogwarts_hard30_delta_v4" + version)
            self.assertEqual(sum(play(old, life * 3)), 66)
        w = make(19)
        self.assertEqual(play(w, life * 2), [5] * 8)
        self.assertEqual(w.ceiling(), 338)
        self.assertEqual(play(w, ["feed seeds", "inspect ashes", "advance"]), [-2, 0, 0])
        self.assertEqual(w.ceiling(), 296)
        self.assertEqual(play(w, ["feed nectar", "feed seeds"]), [7, -7])
        w.reset()
        play(w, life * 2)
        self.assertEqual(play(w, life), [-2, 0, -14, -20])
        self.assertEqual(sum(w.ages), 252)
        self.assertFalse(w.success)
        w.reset()
        play(w, life * 2 + ["feed seeds", "home forest", "cast vitality"])
        self.assertEqual(play(w, ["feed nectar", "advance"]), [17, 45])
        self.assertEqual(sum(w.ages), 315)
        self.assertTrue(w.success)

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

    def test_reversible_vault(self):
        for v in (0, 1):
            w = make(23, v)
            path = route(23, v)
            self.assertEqual(play(w, path), [0, 0, 0, 18, 18, 10, 5, 10, 10, 0, 10, 0, 10, 5, 4])
            w.reset()
            first, second = path[3:5]
            self.assertEqual(play(w, ["fit copper", second, first, "remove fitting 1", first]),
                             [-7, 18, -3, 7, 18])
            self.assertEqual(tuple(w.tool), w.key)
            play(w, path[5:])
            self.assertTrue(w.success)
            w.reset()
            self.assertEqual(play(w, [first, "remove fitting 1", first, "remove fitting 1"]),
                             [18, -18, 15, -15])
            self.assertEqual(play(w, ["fit copper", "remove fitting 1"] * 2), [-7, 7, -10, 10])
            self.assertEqual(play(w, [first, first, second, "remove fitting 2", "remove fitting 2"]),
                             [15, 0, 18, -18, 0])
            self.assertEqual(w.tool, [w.key[0], None])
            self.assertEqual(w.step("inspect knife")[0], "Steady resonance.")
            w.reset()
            play(w, path[3:8])
            play(w, ["remove fitting 1", first, "remove fitting 2"])
            self.assertTrue(w.finished)
            self.assertEqual(tuple(w.tool), w.key)
            for version in ("", *(f"_{n}" for n in range(1, 10))):
                old = make(23, v, policy="hogwarts_hard30_delta_v4" + version)
                self.assertNotIn("remove fitting 1", old.commands)
                self.assertEqual(play(old, [path[9], "fit copper", "open casing"]), [10, 0, 0])

    def test_hidden_fittings_and_claims(self):
        for v in (0, 1):
            w = make(23, v)
            self.assertEqual(play(w, ["fit copper", "open casing"]), [-7, -20])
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

    def test_broom_repair_and_global_credit(self):
        path = ["install oak", "install steel", "install storm", "install reed",
                "install jade", "cast efficiency", "cast steering"]
        cycle = ["full course", "install oak"]
        w = make(27)
        self.assertEqual(play(w, path)[0], -10)
        before = w.score
        self.assertEqual(play(w, cycle * 2), [-10, 0, -10, 0])
        self.assertEqual(w.wear, 0)
        self.assertEqual(w.score, before - 20)
        for version in ("", *(f"_{n}" for n in range(1, 11))):
            old = make(27, policy="hogwarts_hard30_delta_v4" + version)
            self.assertEqual(play(old, path + cycle)[-2:], [-10, 10])
        for v in (0, 1):
            w = make(27, v)
            self.assertEqual(play(w, ["full course", "install oak", "install maple", "install maple"]),
                             [0, -10, 20, 0])
            self.assertEqual(len(w.winning_designs(v)), 23)
            for parts, mods in w.winning_designs(v):
                w.reset()
                play(w, ["install " + opts[x] for opts, x in zip(w.components, parts)])
                play(w, ["cast " + charm for charm in sorted(mods)])
                self.assertEqual(w.score, 80 + 5 * len(mods))
                self.assertTrue(w.step("full course")[1].success)

    def test_optics_layouts_and_rewards(self):
        from .optics import winning_layouts

        for v in (0, 1):
            layouts = winning_layouts(v)
            self.assertTrue(any("lens" in {t for t, _ in tools.values()} for _, tools, _ in layouts))
            for i in (28, 29):
                w = make(i, v)
                self.assertEqual(play(w, ["prism c2", "remove c2", "prism c3", "converter c2"]),
                                 [-5, 5, 10, 10])
                for source, tools, _ in layouts:
                    w.reset()
                    placements = [" ".join(filter(None, (kind, angle, cell)))
                                  for cell, (kind, angle) in tools.items()]
                    play(w, placements + ["source " + w.labels[source]])
                    self.assertEqual(w.score, 50)
                    self.assertEqual(play(w, ["activate", "activate", "open"]), [46, 0, 4])
                    self.assertTrue(w.success)

    def test_optics_exploration_and_alarm(self):
        for i in (28, 29):
            w = make(i)
            setup = ["source a", "converter c2", "prism c3"]
            play(w, setup + ["magic slash c4"])
            self.assertEqual(w.step("activate")[1].reward, -20)
            self.assertTrue(w.finished)
            self.assertFalse(w.routes_seen)
            w.reset()
            shot = setup + ["mirror back a3", "activate"]
            self.assertEqual(play(w, shot), [10, 10, 10, 5, 12])
            self.assertEqual(play(w, ["activate", "remove a3", "magic back a3", "activate"]),
                             [0, -15, 5, 10])
            w.reset()
            w.restore_history([{"steps": [{"action": a} for a in shot]}])
            self.assertEqual(play(w, shot), [10, 10, 10, 5, 10])
            self.assertEqual(w.discovery_credit, 0)

    def test_optics_same_physics(self):
        rng = Random(72)
        for v in (0, 1):
            w = make(28, v)
            old = legacy(28, v)
            for i, expected in enumerate((10, 0, 0, 0, 0)):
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

    def test_device_distance(self):
        for v in (0, 1):
            w = make(30, v)
            self.assertEqual(w.distance, 12)
            self.assertEqual(play(w, route(30, v)), [4, 4, 4, 4, 19, 4, 4, 24, 4, 4, 4, 21])
            self.assertEqual(w.distance, 0)
            w.reset()
            self.assertEqual(play(w, ["inspect", "cool", "purge", "inspect", "inspect"]), [0, 0, 0, -10, 0])

        w = make(30)
        choices = ["crystal blue", "rotate cw", "rune moon"]
        play(w, ["energy 4"] + choices)
        self.assertEqual(w.distance, 11)
        self.assertEqual(play(w, ["activate", "cool", "activate"]), [-15, 4, 19])
        w.reset()
        play(w, ["energy 3"] + choices)
        self.assertEqual(w.distance, 12)
        self.assertEqual(w.step("activate")[1].reward, 4)
        self.assertEqual((w.stage, w.distance), (0, 11))

    def test_device_routes_with_misfires(self):
        # Restricting the planner to successful firings overestimates both by one.
        for v, direction, expected in ((0, "cw", 10), (1, "ccw", 11)):
            w = make(30, v)
            play(w, ["energy 1", "crystal red", "rotate " + direction, "rune sun"])
            self.assertEqual(w.distance, expected)

    def test_legacy_device(self):
        for v in (0, 1):
            w = make(30, v, policy="hogwarts_hard30_delta_v4_12")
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
