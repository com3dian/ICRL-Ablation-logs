"""Sudoku puzzles for the ICRL experiments (9x9, unique solution).

Puzzle generation:
  1. a random complete grid (randomised backtracking),
  2. blanks are dug one cell at a time in random order; a cell is only emptied if the puzzle
     still has exactly one solution, until `k` cells are blank,
  3. each puzzle is labelled with the simplest technique that solves it:
       naked   - naked singles only (a cell with one possible digit)
       hidden  - also needs hidden singles (a digit with one possible cell in a row/column/box)
       search  - singles get stuck; needs search / harder techniques

Grids are 81-character strings, row by row, '.' = blank. Cells are named r<row>c<col>, 1-based.

    python sudoku.py --k 10 20 30 40 --n 100     # writes data/sudoku_k10.json ... sudoku_k40.json
"""
import argparse
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
DIGITS = "123456789"

ROWS = [[r * 9 + c for c in range(9)] for r in range(9)]
COLS = [[r * 9 + c for r in range(9)] for c in range(9)]
BOXES = [[(br * 3 + r) * 9 + bc * 3 + c for r in range(3) for c in range(3)] for br in range(3) for bc in range(3)]
UNITS = ROWS + COLS + BOXES
PEERS = [sorted({p for u in UNITS if i in u for p in u} - {i}) for i in range(81)]


def cell_name(i):
    return f"r{i // 9 + 1}c{i % 9 + 1}"


def candidates(grid, i):
    return set(DIGITS) - {grid[p] for p in PEERS[i]}


def count_solutions(grid, limit=2):
    """Number of solutions of `grid` (list of chars), stopping at `limit`."""
    grid = list(grid)
    best, best_c = None, None
    for i in range(81):
        if grid[i] == ".":
            c = candidates(grid, i)
            if not c:
                return 0
            if best is None or len(c) < len(best_c):
                best, best_c = i, c
                if len(c) == 1:
                    break
    if best is None:
        return 1
    n = 0
    for d in best_c:
        grid[best] = d
        n += count_solutions(grid, limit - n)
        if n >= limit:
            break
    return n


def random_full_grid(rng):
    grid = ["."] * 81

    def fill(i):
        if i == 81:
            return True
        ds = list(candidates(grid, i))
        rng.shuffle(ds)
        for d in ds:
            grid[i] = d
            if fill(i + 1):
                return True
        grid[i] = "."
        return False

    fill(0)
    return "".join(grid)


def technique(puzzle):
    """Simplest technique level that solves the puzzle: naked < hidden < search."""
    def run(use_hidden):
        g = list(puzzle)
        while "." in g:
            progress = False
            for i in range(81):  # naked singles
                if g[i] == ".":
                    c = candidates(g, i)
                    if len(c) == 1:
                        g[i] = c.pop()
                        progress = True
            if not progress and use_hidden:
                for u in UNITS:  # hidden singles
                    for d in DIGITS:
                        if d in (g[i] for i in u):
                            continue
                        spots = [i for i in u if g[i] == "." and d in candidates(g, i)]
                        if len(spots) == 1:
                            g[spots[0]] = d
                            progress = True
            if not progress:
                return False
        return True
    if run(False):
        return "naked"
    if run(True):
        return "hidden"
    return "search"


def make_puzzle(rng, k, max_tries=20):
    """A puzzle with exactly k blanks and a unique solution (None if k is too high for this grid)."""
    for _ in range(max_tries):
        solution = random_full_grid(rng)
        grid = list(solution)
        order = list(range(81))
        rng.shuffle(order)
        blanks = 0
        for i in order:
            if blanks == k:
                break
            keep = grid[i]
            grid[i] = "."
            if count_solutions(grid) == 1:
                blanks += 1
            else:
                grid[i] = keep
        if blanks == k:
            return "".join(grid), solution
    return None


def format_grid(puzzle):
    """Grid as shown to the model: row/column labels, box separators, '.' for blanks."""
    lines = ["      c1 c2 c3   c4 c5 c6   c7 c8 c9"]
    for r in range(9):
        if r in (3, 6):
            lines.append("     " + "-" * 9 + "+" + "-" * 10 + "+" + "-" * 10)
        row = puzzle[r * 9:(r + 1) * 9]
        lines.append(f"r{r + 1}    " + " |  ".join("  ".join(row[b * 3:(b + 1) * 3]) for b in range(3)))
    return "\n".join(lines)


def build_dataset(k, n, seed=0):
    rng = random.Random(f"sudoku-{k}-{seed}")
    seen, items = set(), []
    while len(items) < n:
        res = make_puzzle(rng, k)
        if res is None or res[0] in seen:
            continue
        puzzle, solution = res
        seen.add(puzzle)
        items.append({"id": f"k{k}_{len(items):03d}", "puzzle": puzzle, "solution": solution, "k": k,
                      "blanks": [cell_name(i) for i in range(81) if puzzle[i] == "."],
                      "technique": technique(puzzle)})
    return items


# ---------------------------------------------------------------------------
# ICRL environment
# ---------------------------------------------------------------------------
SUDOKU_ENVS = {f"sudoku_k{k}": dict(k=k, description=f"Sudoku 9x9, {k} blank cells, unique solution")
               for k in range(5, 61)}
FORMAT_FILE = HERE / "configs" / "sudoku_format.txt"   # replaces the few-shot file
MAX_REWARD = 100

# instructions: same wording as the Game of 24 ones, adapted to one total reward and a list of filled cells
_FMT = "<answer>r1c1=?, r1c2=?, ...</answer>"
exploitation_instruction = (
    "Instruction: You will be given multiple <attempt>…</attempt> examples, each showing a candidate Response, "
    "and the Reward of the Response. Your task: Based on the previous attempts, try your best to "
    f"produce a response that can achieve higher rewards, and put it in `{_FMT}` format.")
exploration_instruction = (
    "Instruction: Examine all the `<attempt>…</attempt>` examples, each showing a candidate Response and its "
    "Reward.  Provide a response that is different from every single one of the previous attempts demonstrated "
    "in the context, while making sure it correctly follows the task instruction. Make sure the response "
    f"correctly follows the task instruction, and put it in `{_FMT}` format.")
format_instruction = (
    f" Only make one attempt, and put your answer in `{_FMT}` format: one entry for every cell listed in "
    "\"Cells to fill\", each `r<row>c<column>=<digit 1-9>`, separated by commas. Whether the answer is correct "
    "or not, do not try again. \n")

_ENTRY_RE = re.compile(r"r\s*([1-9])\s*c\s*([1-9])\s*=\s*(\d)", re.IGNORECASE)


def parse_entries(text):
    """All r<row>c<col>=<digit> entries in `text`, in order, as (cell index, digit char)."""
    return [((int(r) - 1) * 9 + int(c) - 1, d) for r, c, d in _ENTRY_RE.findall(text or "")]


def canonical(entries):
    return ", ".join(f"{cell_name(i)}={d}" for i, d in entries)


def fallback_answer(generated):
    """No <answer> tag: use the text after the last '**Response**', else the last paragraph with entries."""
    if "**Response**" in generated:
        return generated.rsplit("**Response**", 1)[1]
    paras = [p for p in re.split(r"\n\s*\n", generated) if _ENTRY_RE.search(p)]
    return paras[-1] if paras else ""


def puzzle_block(puzzle):
    blanks = [cell_name(i) for i in range(81) if puzzle[i] == "."]
    return f"**Puzzle**:\n{format_grid(puzzle)}\nCells to fill ({len(blanks)}): {' '.join(blanks)}\n"


class SudokuEnv:
    """Reward = share of the rows/columns/boxes that contain at least one blank cell and are, after filling,
    complete with nine different digits; scaled to 0-100. Units that are already complete in the puzzle are
    not scored. 100 <=> solved (the solution is unique). Only this total is shown to the model."""

    def __init__(self, name):
        self.name = name
        self.description = SUDOKU_ENVS[name]["description"]
        self.items = {it["puzzle"]: it for it in json.load(open(DATA_DIR / f"{name}.json"))}

    def questions(self):
        return list(self.items)

    def evaluate(self, puzzle, answer):
        item = self.items[puzzle]
        grid = list(puzzle)
        entries = parse_entries(answer)
        issues = {"given_cell": 0, "duplicate": 0, "zero_digit": 0}
        filled = set()
        for i, d in entries:
            if puzzle[i] != ".":
                issues["given_cell"] += 1
            elif i in filled:
                issues["duplicate"] += 1
            elif d == "0":
                issues["zero_digit"] += 1
            else:
                grid[i] = d
                filled.add(i)
        blanks = [i for i in range(81) if puzzle[i] == "."]
        issues["missing"] = sum(grid[i] == "." for i in blanks)
        issues["wrong"] = sum(grid[i] not in (".", item["solution"][i]) for i in blanks)
        scored = [u for u in UNITS if any(puzzle[i] == "." for i in u)]
        ok = [u for u in scored if sorted(grid[i] for i in u) == list(DIGITS)]
        solved = "".join(grid) == item["solution"]
        assert solved == (len(ok) == len(scored)), "unique solution: all scored units ok <=> solved"
        reward = round(MAX_REWARD * len(ok) / len(scored))
        log = [f"entries {len(entries)}, filled {len(filled)}/{len(blanks)}, wrong {issues['wrong']}, "
               f"missing {issues['missing']}, ignored: given {issues['given_cell']}, duplicate {issues['duplicate']}, "
               f"zero {issues['zero_digit']}",
               f"units ok {len(ok)}/{len(scored)} (rows {sum(u in ok for u in ROWS)}, cols {sum(u in ok for u in COLS)}, "
               f"boxes {sum(u in ok for u in BOXES)}) -> reward {reward}"]
        return {"step_rewards": [], "final_reward": reward, "total": reward, "solved": solved,
                "final_value": None, "display": None, "debug_log": log,
                "cells_wrong": issues["wrong"], "cells_missing": issues["missing"]}


def make_sudoku_env(name):
    return SudokuEnv(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, nargs="+", default=[10, 20, 30, 40], help="number of blank cells")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    for k in a.k:
        items = build_dataset(k, a.n, a.seed)
        for it in items:  # self-check: unique solution, solution consistent with the givens and the rules
            assert count_solutions(list(it["puzzle"])) == 1
            assert all(p in (".", s) for p, s in zip(it["puzzle"], it["solution"]))
            assert all(sorted(it["solution"][i] for i in u) == list(DIGITS) for u in UNITS)
        out = DATA_DIR / f"sudoku_k{k}.json"
        with open(out, "w") as f:
            json.dump(items, f, indent=1)
        tech = {t: sum(it["technique"] == t for it in items) for t in ("naked", "hidden", "search")}
        print(f"k={k}: {len(items)} puzzles -> {out}  techniques {tech}")
    print("\nexample:\n" + format_grid(items[0]["puzzle"]))


if __name__ == "__main__":
    main()
