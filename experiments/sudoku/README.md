# Sudoku ICRL: does a reward help on a task the model could verify itself?

In Sudoku, whether an answer is correct can be checked from the puzzle alone. The reward therefore carries no information that the model could not compute itself. If showing the reward still helps, the gain comes from the model's own verification being unreliable, not from new information.

This folder holds the Sudoku task:

- the puzzle generator,
- the reward,
- the data,
- the plot script,
- the results.

The ICRL loop itself is the shared runner `../game24_custom/game24_hidden_icrl.py`, used with `--env sudoku_k<k>`. The runner imports `sudoku.py` from this folder, and Sudoku runs write to `outputs/` here by default.

## Task

- **Puzzles:** 9×9 puzzles with `k` blank cells and a unique solution, from `sudoku.py`.
  - The generator digs cells out of a random full grid one at a time. A cell is emptied only if the solution stays unique.
  - `data/sudoku_k{10,12,14,16,20,30,40,50}.json` hold 100 puzzles each.
  - The main experiment uses **k = 20**.
- **Prompt:** the grid with row and column labels, plus the list of cells to fill.
  - The model answers `<answer>r1c1=?, r1c2=?, ...</answer>` with one entry per blank.
  - It may reason in free text first. Only the parsed entries go into the history.
- **Default instructions:** both conditions use identical wording. For a fixed history, only the reward lines differ.
  - With no visible history (including round 0), the model simply solves the puzzle.
  - Odd rounds use earlier attempts to find the best solution. Even rounds encourage a different approach. Both allow the same correct answer.
  - 100 puzzles × 51 rounds.
  - Each puzzle has its own context.

### Reward (0–100, one total only)

```
scored units = rows / columns / boxes that contain at least one blank cell
reward       = round(100 × #scored units complete with digits 1–9 / #scored units)
```

- Units that are already complete in the puzzle are not scored. Otherwise the model would get points for nothing.
- Entries that target given cells, repeat an earlier entry, or use digit 0 are ignored. Missing cells leave their units incomplete.
- `reward = 100` ⇔ solved, because the solution is unique. The code asserts this.
- The model sees only this total. It never sees a per-unit or per-cell breakdown, which would give away which cells are wrong.

## Original experiment (Qwen4-35B-A3B UD-IQ4_XS, llama.cpp, thinking off, 4096 max tokens)

The results below use the original prompts at commit `84129f0`. Those prompts referred to rewards in both groups, assumed prior attempts even in round 0, and required a different answer during exploration. Start a fresh run to evaluate the revised prompts.

Two groups ran on the same 100 puzzles:

| Group | Run directory |
|---|---|
| No reward | `outputs/sudoku_k20_noreward_api_qwen4-35b-a3b_20261216_070509/` |
| Reward | `outputs/sudoku_k20_api_qwen4-35b-a3b_20261216_070509/` |

- **Reward group:** each previous attempt is shown with its `**Reward**: N`.
- **No-reward group:** each previous attempt is shown without its reward.

Launch script: `scripts/run_sudoku_k20.sh`. It starts llama-server, then runs both groups through `run_many.py` as one shared queue of 200 puzzle chains with 8 concurrent requests.

The k calibration (round 0 only, 25 puzzles per k) is in `outputs/sudoku_calib/`. `outputs/_aborted/sudoku_k16/` is a k=16 run that was stopped after one minute.

### Results

| Exploit rounds | No reward | Reward |
|---|---|---|
| Solve rate: first 5 / all / last 10 | 35.0 / 37.8 / 40.9 % | 74.2 / 89.3 / 94.5 % |
| Mean score: all | 82.9 | 97.3 |
| Wrong cells: first 5 → last 10 | 3.49 → 2.79 | 1.41 → 0.21 |
| Re-solve rate (puzzle solved in an earlier round) | 39.3 % | 94.6 % |

Overall stats (both groups):

| | No reward | Reward |
|---|---|---|
| Puzzles solved at least once (all rounds) | 100 | 100 |
| Explore answers identical to an earlier answer | 50.4 % | 76.2 % |
| Truncated / no `<answer>` tag (of 5100) | 27 / 383 | 9 / 194 |
| Mean completion tokens | 848 | 634 |

Paired bootstrap over puzzles, reward minus no reward, 10 000 resamples:

| Exploit rounds | Solve rate | Mean score |
|---|---|---|
| All | +51.4 [+47.1, +55.6] | +14.4 [+12.9, +15.9] |
| Last 10 | +53.6 [+48.6, +58.7] | — |

The no-reward group's own trend (last 10 minus first 10 exploit rounds) is +5.3 [+0.9, +9.8].

**Reading.** Both groups hit the correct grid at least once on every puzzle. The difference is whether they can pick it out again.

- In the no-reward group's exploit rounds from round 11 on, the most frequent earlier answer is the correct one 79 % of the time. The model nevertheless picks it only 41 % of the time and solves about 40 %. A plain majority vote over its own history would do about twice as well.
- The reward does the selection that the model's self-verification fails to do. Compare Huang et al. 2023, *LLMs Cannot Self-Correct Reasoning Yet*.
- This majority-vote analysis was post hoc.

**Caveat: explore rounds.** Sudoku has a unique solution. Once a puzzle is solved, the explore instruction ("different from every previous attempt") can only be followed by answering wrongly. The model mostly repeats the solved answer instead. Explore solve rates therefore measure instruction violation, not exploration quality. Use exploit rounds for conclusions.

## Usage

```bash
# puzzles (seeded; writes data/sudoku_k<k>.json)
python sudoku.py --k 20 --n 100

# a run (from the shared runner's folder)
cd ../game24_custom
python game24_hidden_icrl.py --backend mock --env sudoku_k20 --rounds 4 --num_samples 5            # smoke test
python run_many.py --concurrency 8 --common "--backend api --base_url http://127.0.0.1:8000/v1 \
    --model qwen4-35b-a3b --think --max_tokens 4096 --env sudoku_k20" --run noreward="--no_reward" --run reward=""

# curves (needs matplotlib; the vllm env has none, so use another python)
python plot_sudoku.py outputs/sudoku_k20_api_* outputs/sudoku_k20_noreward_api_* --out outputs/sudoku_k20_qwen4_curves.png
```
