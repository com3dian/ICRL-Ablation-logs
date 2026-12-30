"""Cross-episode invariants, inference checks and bounded searches for Hard 30."""

import random
import unittest
from itertools import combinations, permutations, product

from experiments.hogwartsworld_hard10 import make as make10

from . import TASKS, make
from .audit import paths, rank, replay


def see(w, action):
    return w.step(action)[0]


def run(w, actions):
    w.reset()
    for a in actions:
        if w.finished:
            break
        see(w, a)
    return w.success


def route(n, v=0):
    return list(paths(v))[n - 1]


class Protocol(unittest.TestCase):
    def test_solved_and_repeatable(self):
        self.assertEqual(len(TASKS), 30)
        for v in (0, 1):
            for i, (name, path) in enumerate(zip(TASKS, paths(v), strict=True), 1):
                with self.subTest(v=v, i=i):
                    w = make(name, v)
                    goal = w.reset()
                    trace = list(replay(w, path))
                    self.assertTrue(trace[-1][2].success)
                    self.assertTrue(all(not s.finished for _, _, s in trace[:-1]))
                    self.assertEqual(sum(s.reward for _, _, s in trace), 100)
                    self.assertEqual(goal, w.reset())
                    self.assertEqual(trace, list(replay(w, path)))
                    self.assertEqual(trace, list(replay(make(i, v + 2), path)))
                    if i <= 10:
                        self.assertEqual(trace, list(replay(make10(i, v), path)))
                    else:
                        self.assertFalse(run(make(i, 1 - v), path))
                    with self.assertRaises(RuntimeError):
                        w.step("submit")

    def test_commands(self):
        rng = random.Random(67)
        for i, v in product(range(11, 31), range(2)):
            w = make(i, v)
            for first in [*w.commands, "unknown"]:
                w.reset()
                while not w.finished:
                    obs, s = w.step(first if not w.steps else rng.choice(w.commands))
                    self.assertTrue(obs, (i, first))
                    self.assertEqual(s.success, s.score == 100)
                    self.assertTrue(0 <= s.score <= 100)
                    self.assertLessEqual(w.steps, 15)
            w = make(i, v, limit=1)
            _, s = w.step("invalid")
            self.assertTrue(s.finished)
            self.assertFalse(s.success)

    def test_controlled_pairs(self):
        for v in (0, 1):
            for i in (16, 21, 24, 28):
                a, b = make(i, v), make(i + 1, v)
                self.assertNotEqual(a.goal, b.goal)
                self.assertTrue(a.goal.startswith(b.goal))
                self.assertEqual(a.commands, b.commands)
                self.assertEqual(list(replay(a, route(i, v))), list(replay(b, route(i, v))))
                for cmd in a.commands:
                    a.reset()
                    b.reset()
                    self.assertEqual(a.step(cmd), b.step(cmd))


class RewardGuidance(unittest.TestCase):
    def test_reference_feedback_and_bounds(self):
        for v in (0, 1):
            for n in (12, 15, 16, 17, 19, 21, 22, 27, 28, 29, 30):
                with self.subTest(n=n, v=v):
                    w = make(n, v)
                    for a, _, step in replay(w, route(n, v)):
                        self.assertGreaterEqual(step.reward, 0, a)
                        self.assertEqual(step.score == 100, step.success)
                        if a.split()[0] in (
                            "move",
                            "sleep",
                            "take",
                            "give",
                            "drink",
                            "install",
                            "mirror",
                            "magic",
                            "prism",
                            "cast",
                            "feed",
                            "home",
                        ) and not (n == 27 and a.startswith("cast")):
                            self.assertGreater(step.reward, 0, a)

    def test_nursery_and_stair_detours(self):
        for v in (0, 1):
            w = make(12, v)
            run(w, route(12, v)[:4])
            before = w.score
            self.assertLess(w.step("sleep c")[1].reward, 0)
            run(w, route(12, v)[:5])
            self.assertGreater(w.score, before)
            w = make(15, v)
            run(w, route(15, v)[:3])
            back = ("take left", "take middle", "take right")[w.doors(w.state).index("a")]
            self.assertLess(w.step(back)[1].reward, 0)

    def test_group_cost_before_binding(self):
        for v in (0, 1):
            for n in (16, 17):
                w = make(n, v)
                run(w, route(n, v)[:3])
                before = w.score
                # Both candidates pass a solo test. One clashes and the
                # other takes pupil four's last remaining option.
                for i in (0, 5):
                    self.assertLess(w.step(f"give {w.labels[i]} to 2")[1].reward, 0)
                    self.assertIn("steady", see(w, "test 2"))
                    self.assertLessEqual(w.score, before)
                    see(w, "release 2")
                    self.assertEqual(w.score, before)
                self.assertGreater(w.step(route(n, v)[3])[1].reward, 0)

    def test_ash_and_breath(self):
        for v in (0, 1):
            w = make(19, v)
            run(w, route(19, v)[:4])
            self.assertGreater(w.score, w.ages[0] * 3 // 10)
            run(w, route(19, v)[:2] + ["cast vitality", "advance"])
            self.assertLess(w.score, w.ages[0] * 3 // 10)
            for n in (21, 22):
                w = make(n, v)
                path = route(n, v)
                run(w, path[:6])
                premature = w.step(path[7])[1].reward
                run(w, path[:6])
                self.assertGreater(w.step(path[6])[1].reward, premature)

    def test_optical_and_device_previews(self):
        for v in (0, 1):
            for n in (28, 29):
                w = make(n, v)
                run(w, route(n, v)[:-2])
                before = w.score
                self.assertFalse(w.lit)
                self.assertFalse(w.step("open")[1].success)
                self.assertLess(w.step("rotate c4")[1].reward, 0)
                see(w, "rotate c4")
                self.assertEqual(w.score, before)
                self.assertFalse(w.lit)
                see(w, "activate")
                self.assertTrue(w.step("open")[1].success)
            w = make(30, v)
            init = w.memory
            path = route(30, v)
            run(w, path[:4])
            self.assertEqual(w.score, 22)
            self.assertLess(w.step("energy 1")[1].reward, 0)
            see(w, path[0])
            self.assertEqual(w.score, 22)
            self.assertEqual((w.memory, w.stage), (init, 0))


class Experiments(unittest.TestCase):
    def test_fig_delayed_failure(self):
        for v in (0, 1):
            w = make(11, v)
            path = route(11, v)
            path[path.index("cool donor")] = "accelerate mother"
            del path[4:6]
            self.assertFalse(run(w, path))
            self.assertEqual(w.juice, "deep purple")
            self.assertTrue(w.clean_test)
            self.assertLess(w.score, 100)

    def test_nursery_escape_and_stress(self):
        for v in (0, 1):
            w = make(12, v)
            run(w, ["dusk", "dusk"])
            self.assertTrue(w.injured)
            path = route(12, v)
            path.insert(-1, "dusk")
            self.assertFalse(run(w, path))
            self.assertTrue(w.escaped)

    def test_unique_unicorn_order(self):
        for v in (0, 1):
            w = make(13, v)
            options = {}
            for x in "abcdefgh":
                w.reset()
                h = see(w, "history " + x)
                readings = [see(w, test + " " + x) for test in ("examine", "teeth", "rings", "aura")]
                options[x] = set()
                for n in range(1, 9):
                    dev = n - ("freeze" in h)
                    coat = dev + 2 * ("growth" in h)
                    if readings == [
                        w.traits[min(coat // 2, 4)],
                        str((dev + 2 * ("diet" in h)) // 3),
                        str(0 if "regrowth" in h else max(0, coat - 3)),
                        str((dev - 2 * ("illness" in h)) // 3),
                    ]:
                        options[x].add(n)
            a, b, c, d, e, f, g, h = w.labels
            solutions = []
            for labels in permutations("abcdefgh"):
                pos = {x: n for n, x in enumerate(labels, 1)}
                if (
                    all(pos[x] in options[x] for x in pos)
                    and pos[d] - pos[a] == 3
                    and pos[b] < pos[c]
                    and abs(pos[g] - pos[h]) == 1
                    and pos[f] - pos[d] == 2
                    and pos[c] < pos[e] < pos[g]
                ):
                    solutions.append("".join(labels))
            self.assertEqual(solutions, [w.labels])
            self.assertTrue(run(w, rank(solutions[0])))
            run(w, rank(solutions[0][::-1]))
            self.assertEqual(w.score, 0)

    def test_causal_interventions(self):
        for v in (0, 1):
            w = make(14, v)
            run(w, ["repair barrier", "simulate"])
            self.assertEqual(w.result, (True, False))
            effective = []
            for pair in combinations(w.parts, 2):
                run(w, ["repair " + x for x in pair] + ["simulate"])
                if w.result[1]:
                    effective.append(set(pair))
            self.assertEqual(effective, [w.roots])

    def test_stair_search(self):
        for v in (0, 1):
            w = make(15, v)
            queue = [(w.state, ())]
            seen = set(queue)
            wins = {}
            for depth in range(15):
                layer = []
                for s, order in queue:
                    if s[:2] == ("h", 7):
                        wins.setdefault(order, depth + 1)
                        continue
                    for a in w.commands:
                        ns = w.transition(s, a)
                        no = order + (s[0],) if s[1] != ns[1] else order
                        if (ns, no) not in seen:
                            seen.add((ns, no))
                            layer.append((ns, no))
                queue = layer
            self.assertIn(min(wins.values()), range(10, 13))
            self.assertLess(len(wins), 6)

    def test_wand_assignment(self):
        for v in (0, 1):
            w = make(17, v)
            candidates = []
            for n in range(1, 7):
                matches = []
                for x in "abcdef":
                    w.reset()
                    see(w, f"give {x} to {n}")
                    if "steady" in see(w, f"test {n}"):
                        matches.append(x)
                candidates.append(matches)
            fits = [p for p in permutations("abcdef") if all(x in m for x, m in zip(p, candidates))]
            self.assertGreater(len(fits), 1)
            self.assertEqual(sum(not w.interference(p) for p in fits), 1)
            w.reset()
            see(w, "give " + candidates[0][0] + " to 1")
            see(w, "spark 1")
            self.assertIn("Release", see(w, "give " + candidates[0][1] + " to 1"))
            see(w, "release 1")
            self.assertNotIn(1, w.held)

    def test_lifespan_bounds(self):
        for v in (0, 1):
            w = make(18, v)
            for x in "abcdefgh":
                r = w.record(x)
                samples = [w.age(r, t) for t in range(r[2], r[3] + 1)]
                self.assertEqual(w.bounds[x], (min(samples), max(samples)))
            left = set(w.labels)
            order = []
            for _ in range(3):
                # If every lower bound beats all remaining upper bounds, the ordering holds
                # for the entire Cartesian product of unknown wake dates.
                unique = [x for x in left if all(w.bounds[x][0] > w.bounds[y][1] for y in left - {x})]
                self.assertEqual(len(unique), 1)
                order.extend(unique)
                left.remove(unique[0])
            self.assertTrue(run(w, rank(order)))
            self.assertNotEqual(order, sorted(w.labels, key=lambda x: w.record(x)[0], reverse=True)[:3])

    def test_all_phoenix_policies(self):
        for v in (0, 1):
            w = make(19, v)
            choices = list(product(range(3), repeat=3))
            best = greedy = wins = 0
            peak = max(w.cycle(v, c, 0)[0] for c in choices)
            for policy in product(choices, repeat=3):
                vit = 0
                ages = []
                for c in policy:
                    years, vit = w.cycle(v, c, vit)
                    ages.append(years)
                total = sum(ages)
                if len(set(policy)) == 1:
                    self.assertLess(total, 300)
                if ages[0] == peak:
                    greedy = max(greedy, total)
                best = max(best, total)
                wins += total >= 300
            self.assertLess(greedy, best)
            self.assertTrue(0.01 <= wins / 19683 <= 0.05, wins)

    def test_measured_means(self):
        for v in (0, 1):
            w = make(20, v)
            means = {}
            for x in "abcdef":
                w.reset()
                c = "xy"[ord(x) % 2]
                reference = float(see(w, "calibrate " + c).split()[3])
                times = [
                    float(see(w, f"measure {x}{n} in {c}").split()[1]) * 20 / reference for n in "123"
                ]
                means[x] = sum(times) / 3
            self.assertTrue(run(w, rank(sorted(means, key=means.get)[:3])))

    def test_underwater_timing(self):
        for v in (0, 1):
            w = make(22, v)
            for cmd in route(22, v):
                if cmd.startswith("drink"):
                    actions = route(22, v)
                    actions.remove(cmd)
                    self.assertFalse(run(w, actions))
            self.assertFalse(run(w, route(22, v)[:-1] + ["wait", "wait", "reach shore"]))

    def test_vault_alternatives(self):
        for v in (0, 1):
            path = route(23, v)
            w = make(23, v)
            i = path.index("pick lock") + 1
            j = path.index("attach wire to wood")
            for brace in (["clamp 100"] if v else ["clamp 150"], ["brace with glass", "apply resin"]):
                self.assertTrue(run(w, path[:i] + brace + path[j:]))
            self.assertFalse(run(w, path[:i] + ["inspect scale"] * 3))
            self.assertTrue(w.finished)
            self.assertFalse(run(w, path[:-3] + path[-2:]))

    def test_family(self):
        for v in (0, 1):
            w = make(25, v)
            (claim,) = w.solutions()
            self.assertTrue(run(w, [f"{k} {x}" for k, x in claim.items()] + ["submit"]))
            self.assertFalse(run(w, ["heir " + claim["heir"], "submit"]))
            self.assertEqual(w.score, 25)

    def test_conservation(self):
        for v in (0, 1):
            w = make(26, v)
            total = sum(w.levels.values())
            for a in route(26, v):
                see(w, a)
                self.assertEqual(total, sum(w.levels.values()) + w.tank)
                self.assertIn(w.tank, range(6))
            self.assertTrue(w.success)
            w.reset()
            run(w, ["absorb 30 " + w.rooms[0], "absorb 20 " + w.rooms[0], "inspect tank"])
            self.assertEqual(w.tank, 4)
            self.assertEqual(total - 1, sum(w.levels.values()) + w.tank)

    def test_broom_design_space(self):
        for v in (0, 1):
            w = make(27, v)
            count = wins = 0
            for parts in product(*(range(len(opts)) for opts in w.components)):
                for n in range(3):
                    for mods in combinations(w.charms, n):
                        speed, radius, duration, load, margin = w.performance(v, parts, set(mods))
                        count += 1
                        wins += (
                            speed >= 100
                            and radius <= 5
                            and duration >= 30
                            and load >= 80
                            and margin >= 1
                        )
            self.assertEqual(count, 9216)
            self.assertGreater(wins, 1)
            self.assertLess(wins / count, 0.05)
            run(w, route(27, v)[:-1])
            self.assertEqual(w.score, 85)
            self.assertLess(w.step("clear charms")[1].reward, 0)
            self.assertGreater(w.score, 0)
            run(w, route(27, v)[:5])
            self.assertFalse(w.step("full course")[1].finished)
            self.assertGreater(w.step("cast speed")[1].reward, 0)
            self.assertTrue(w.step("full course")[1].success)

    def test_optics(self):
        for v in (0, 1):
            w = make(29, v)
            path = route(29, v)
            run(w, path[:-1])
            self.assertEqual(w.lit, set("RGB"))
            self.assertLess(w.step("remove c3")[1].reward, 0)
            self.assertGreater(w.score, 0)
            self.assertFalse(w.lit)
            self.assertFalse(run(w, [a for a in path if a != "converter c2"]))

    def test_machine_minimum(self):
        for v in (0, 1):
            w = make(30, v)
            # All first activations need four settings. Before that, cooling/purging is a no-op.
            layer = {(d, w.memory, 0) for d in product(*(range(len(s)) for s in w.settings))}
            self.assert_no_shorter_solution(w, layer, 4, 12)
            self.assertEqual(len(route(30, v)), 12)
            self.assertTrue(run(w, route(30, v)))

            # With three turns spent probing, a different valid first signature
            # leaves too few turns for the two remaining signatures.
            probes = ["inspect"] * 3
            self.assertTrue(run(w, probes + route(30, v)))
            run(
                w,
                probes
                + [
                    "energy 4",
                    ("crystal red", "crystal white")[v],
                    ("rotate cw", "rotate ccw")[v],
                    ("rune star", "rune moon")[v],
                    "activate",
                ],
            )
            self.assertEqual(w.stage, 1)
            self.assert_no_shorter_solution(w, {(tuple(w.dials), w.memory, w.stage)}, 8, 16)

    def assert_no_shorter_solution(self, w, layer, start, deadline):
        seen = set(layer)
        for cost in range(start, deadline):
            todo = set()
            for d, m, i in layer:
                if cost + 3 - i >= deadline:
                    continue
                out, nm = w.fire(w.v, d, m)
                j = i + int(w.matches(i, out))
                self.assertLess(j, 3)
                todo.add((d, nm, j))
                todo.add((d, (0, *m[1:]), i))
                todo.add((d, (m[0], -1, 0, -1), i))
                for k, options in enumerate(w.settings):
                    for n in range(len(options)):
                        todo.add((d[:k] + (n,) + d[k + 1 :], m, i))
            layer = todo - seen
            seen.update(layer)
