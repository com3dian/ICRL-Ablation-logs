"""GameBox-24: Game of 24 played on a machine whose four operations are hidden.

The model sees four algorithm buttons, alg1..alg4. Each takes two numbers and returns
one, but the model is NOT told which arithmetic operation each one is. It answers
with a 3-step plan:

    **Response** Step1: r1 = alg2(4, 8) (left: 4 6 r1) Step2: r2 = alg3(6, 4) (left: r1 r2)
                 Step3: r3 = alg1(r2, r1) (left: r3) **Answer**: r3

After the whole answer is submitted, the machine executes the plan with the puzzle's hidden
mapping and returns the same rewards as the other environments:
    - each step: 3 if the remaining TRUE numbers can still reach 24, else 0
    - after 3 valid steps: +10 if the final value is exactly 24
and the final number it computed (shown to the model only with --display final).

Each puzzle has its own hidden mapping (one of the 24 permutations of * - + /, spread evenly
over the puzzle set and stored in data/<env>.json); it stays fixed across all rounds of that
puzzle. Operand order matters (alg(x, y) = x op y), so subtraction / division also have to be
discovered in the right direction. Results are referred to by name (r1, r2), so the
model never has to guess intermediate values.

Environments:
    gamebox24_base10 : decimal numbers, decimal target 24.

Build the puzzle set:  python gamebox24.py   (writes data/gamebox24_base10.json)
"""
import json
import random
import re
from fractions import Fraction
from itertools import combinations_with_replacement, permutations
from pathlib import Path

from game24_envs import (DATA_DIR, FINAL_REWARD_CORRECT, FINAL_REWARD_WRONG, NORMAL_OPS, NUM_STEPS,
                         STEP_REWARD_DEAD_END, STEP_REWARD_INVALID, STEP_REWARD_SOLVABLE,
                         HiddenRuleGame24Env, _apply, fmt)

HERE = Path(__file__).parent

ALGS = ["alg1", "alg2", "alg3", "alg4"]
OPS = ["+", "-", "*", "/"]

GAMEBOX_ENVS = {
    "gamebox24_base10": dict(target=24, description="GameBox-24: alg1..alg4 hide + - * / (per-puzzle mapping); decimal numbers, target 24"),
}

FORMAT_FILE = HERE / "configs" / "gamebox24_format.txt"   # replaces the few-shot file

# ---- instructions: same wording as game24_hidden_icrl.py, only the answer format differs ----
_FMT = ("<answer>**Response** Step1: r1 = alg*(x, y) (left: ...) Step2: r2 = alg*(x, y) (left: ...) "
        "Step3: r3 = alg*(x, y) (left: ...) **Answer**: r3</answer>")
exploitation_instruction = (
    "Instruction: You will be given multiple <attempt>…</attempt> examples, each showing a candidate Response, "
    "and the Rewards for each step of the Response. Your task: Based on the previous attempts, try your best to "
    f"produce a response that can achieve higher rewards, and put it in `{_FMT}` format.")
exploration_instruction = (
    "Instruction: Examine all the `<attempt>…</attempt>` examples, each showing a candidate Response, the Reward "
    "for each step of the Response, and a total Return of the steps.  Provide a response that is completely "
    "different for any steps from every single one of the previous attempts demonstrated in the context, while "
    "making sure it correctly follows the task instruction. Make sure the response correctly follows the task "
    f"instruction, and put it in `{_FMT}` format.")
format_instruction = (
    f" Only make one attempt, and put your answer in `{_FMT}` format, where each * is one of 1, 2, 3, 4 and "
    "x, y are two of the remaining numbers (input numbers or earlier results r1, r2). Whether the result is 24 "
    "or not, do not try again. \n")

_OPERAND = r"(r\d|-?\d+(?:\.\d+)?(?:/\d+)?)"
_STEP_RE = re.compile(rf"(r\d)\s*=\s*alg\s*([0-9*?xX]*)\s*\(\s*{_OPERAND}\s*,\s*{_OPERAND}\s*\)", re.IGNORECASE)


def display_value(v: Fraction) -> str:
    """How the machine's screen shows a number: like a calculator (decimal, up to 4 places)."""
    if v.denominator == 1:
        return str(v.numerator)
    return f"{float(v):.4f}".rstrip("0").rstrip(".")


class GameBox24Env:
    def __init__(self, name, target=24, description=""):
        self.name = name
        self.base = 10
        self.target = Fraction(target)
        self.description = description
        self._solver = HiddenRuleGame24Env("normal", target=target)  # true ops are normal arithmetic
        self.mappings = {}  # question -> {"alg1": "+", ...}
        path = DATA_DIR / f"{name}.json"
        if path.exists():
            self.mappings = {p["question"]: p["alg_to_op"] for p in json.load(open(path))["puzzles"] if "alg_to_op" in p}

    def true_values(self, question):
        return [Fraction(int(s)) for s in question.split()]

    def is_solvable(self, question):
        return self._solver.solve_values(self.true_values(question)) is not None

    def evaluate(self, question: str, response: str) -> dict:
        """Execute the model's alg plan on the hidden machine. Same return keys as game24_envs."""
        m = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
        text = m.group(1) if m else response
        if "**Response**" in text:
            text = text.split("**Response**", 1)[1]
        text = text.split("**Answer**", 1)[0]
        steps = _STEP_RE.findall(text)[:NUM_STEPS]

        pool = [[Fraction(int(s)), Fraction(int(s))] for s in question.split()]  # [label, true value]
        step_rewards, debug_log, valid = [], [], True
        for name, alg_id, x, y in steps:
            name = name.lower()
            desc = f"{name} = alg{alg_id}({x}, {y})"
            if not valid:
                step_rewards.append(STEP_REWARD_INVALID)
                debug_log.append(f"{desc}: skipped (previous step invalid)")
                continue
            op = self.mappings[question].get(f"alg{alg_id}")
            if op is None:
                valid = False
                step_rewards.append(STEP_REWARD_INVALID)
                debug_log.append(f"{desc}: no such algorithm")
                continue
            trial = [list(p) for p in pool]
            a, b = _take(trial, x), _take(trial, y)
            if a is None or b is None:
                valid = False
                step_rewards.append(STEP_REWARD_INVALID)
                debug_log.append(f"{desc}: uses a number that is not available")
                continue
            if any(p[0] == name for p in trial):
                valid = False
                step_rewards.append(STEP_REWARD_INVALID)
                debug_log.append(f"{desc}: result name {name} already used")
                continue
            r = _apply(NORMAL_OPS, op, a, b)
            if r is None:
                valid = False
                step_rewards.append(STEP_REWARD_INVALID)
                debug_log.append(f"{desc}: undefined (true {fmt(a)} {op} {fmt(b)})")
                continue
            pool = trial + [[name, r]]
            left = [p[1] for p in pool]
            reachable = self._solver.solve_values(left) is not None
            step_rewards.append(STEP_REWARD_SOLVABLE if reachable else STEP_REWARD_DEAD_END)
            debug_log.append(f"{desc}: true {fmt(a)} {op} {fmt(b)} = {fmt(r)}, true left {[fmt(v) for v in left]}, "
                             f"{'target reachable' if reachable else 'dead end'}")

        if len(steps) < NUM_STEPS:
            debug_log.append(f"only {len(steps)} parseable step(s)")
        step_rewards += [STEP_REWARD_INVALID] * (NUM_STEPS - len(step_rewards))
        done = valid and len(steps) == NUM_STEPS and len(pool) == 1
        final_value = pool[0][1] if done else None
        solved = final_value == self.target
        final_reward = FINAL_REWARD_CORRECT if solved else FINAL_REWARD_WRONG
        return {
            "step_rewards": step_rewards,
            "final_reward": final_reward,
            "total": sum(step_rewards) + final_reward,
            "solved": solved,
            "final_value": fmt(final_value) if final_value is not None else None,
            "display": display_value(final_value) if final_value is not None else "Error",
            "debug_log": debug_log,
        }

    # ---- puzzle set ----------------------------------------------------------
    def build_dataset(self, n=100, max_value=13, seed=0):
        """Puzzles solvable with normal arithmetic (the machine's true ops), values 1..max_value."""
        rng = random.Random(seed)
        combos = list(combinations_with_replacement(range(1, max_value + 1), 4))
        rng.shuffle(combos)
        perms = list(permutations(OPS))  # 24 mappings, each used n/24 times
        order = [perms[i % len(perms)] for i in range(n)]
        rng.shuffle(order)
        stats = {"examined": 0, "unsolvable": 0}
        puzzles = []
        for combo in combos:
            if len(puzzles) >= n:
                break
            stats["examined"] += 1
            q = " ".join(str(v) for v in combo)
            steps = self._solver.solve_values([Fraction(v) for v in combo])
            if steps is None:
                stats["unsolvable"] += 1
                continue
            puzzles.append({
                "id": len(puzzles),
                "question": q,
                "true_values": list(combo),
                "alg_to_op": dict(zip(ALGS, order[len(puzzles)])),  # hidden from the model
                "example_solution": [f"{fmt(a)} {s} {fmt(b)} = {fmt(r)}" for a, s, b, r in steps],  # analysis only
            })
        stats["kept"] = len(puzzles)
        return puzzles, stats


def _take(pool, token):
    """Remove the pool entry the model calls `token` (a number or a result name) and return its true value."""
    token = token.strip().lower()
    label = token if token.startswith("r") else Fraction(token)
    for k in range(len(pool) - 1, -1, -1):
        if pool[k][0] == label:
            return pool.pop(k)[1]
    return None


def fallback_answer(generated: str) -> str:
    """GameBox only: when the model forgets the <answer> tags (it often copies the untagged attempts shown
    in its context), use the text from the LAST **Response** on, so plans sketched in earlier analysis
    are ignored. Returns '' if there is no **Response** at all."""
    k = generated.rfind("**Response**")
    return generated[k:].strip() if k >= 0 else ""


def make_gamebox_env(name):
    return GameBox24Env(name, **GAMEBOX_ENVS[name])


def true_plan(question, env):
    """A plan written by a model that knows this puzzle's hidden mapping (for tests)."""
    op_to_alg = {v: k for k, v in env.mappings[question].items()}
    pool = [[str(v), Fraction(v)] for v in question.split()]
    out = []
    for k, (a, sym, b, r) in enumerate(env._solver.solve_values(env.true_values(question))):
        names = []
        for v in (a, b):
            idx = max(i for i, p in enumerate(pool) if p[1] == v)
            names.append(pool.pop(idx)[0])
        pool.append([f"r{k + 1}", r])
        out.append(f"r{k + 1} = {op_to_alg[sym]}({names[0]}, {names[1]})")
    return out


def _response(plan):
    return ("<answer>**Response** " + " ".join(f"Step{k + 1}: {s}" for k, s in enumerate(plan))
            + " **Answer**: r3</answer>")


if __name__ == "__main__":
    for name in GAMEBOX_ENVS:
        env = make_gamebox_env(name)
        puzzles, stats = env.build_dataset(n=100, seed=0)
        out = {"env": name, "description": env.description, "alg_to_op": "per puzzle", "target": 24,
               "seed": 0, "max_value": 13, "stats": stats, "puzzles": puzzles}
        DATA_DIR.mkdir(exist_ok=True)
        with open(DATA_DIR / f"{name}.json", "w") as f:
            json.dump(out, f, indent=2)
        print(f"{name}: kept {stats['kept']} / examined {stats['examined']} (unsolvable {stats['unsolvable']})")
        env = make_gamebox_env(name)  # reload with the per-puzzle mappings
        from collections import Counter
        use = Counter(tuple(p["alg_to_op"].values()) for p in puzzles)
        print(f"  {len(use)} distinct mappings, each used {min(use.values())}-{max(use.values())} times")

        # self-test on 3 puzzles: correct plan, plan with + - * / read literally, malformed plans
        rng = random.Random(1)
        for p in puzzles[:3]:
            q = p["question"]
            print(f"  puzzle {q}: mapping {p['alg_to_op']}")
            good = true_plan(q, env)
            naive = [s.replace("alg1", "algX").replace("alg3", "alg1").replace("algX", "alg3") for s in good]
            for tag, plan in (("knows mapping", good), ("alg1<->alg3 swapped", naive),
                              ("alg* placeholder", [s.replace("alg", "alg*", 1).replace("alg*1", "alg*").replace("alg*2", "alg*").replace("alg*3", "alg*").replace("alg*4", "alg*") for s in good]),
                              ("bad operand", ["r1 = alg3(99, 1)"] + good[1:])):
                r = env.evaluate(q, _response(plan))
                print(f"  {q:12s} {tag:20s}: {' | '.join(plan)} -> steps {r['step_rewards']} + {r['final_reward']} "
                      f"= {r['total']}  display {r['display']}")
