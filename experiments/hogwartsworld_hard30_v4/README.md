# HogwartsWorld Hard 30 V4

Use `hogwarts_hard30_v4` for fresh V4 runs. The V3 selector stays `hogwarts_hard30`. Both versions support the same task names, numbers and 15-action budget. V4.13 keeps tasks 1–3, 5, 7–9 and 11 unchanged. Each task has two fixed instances, selected with variation 0 or 1. Reset restores the initial instance. History can carry over across attempts of that task.

## Offline verification

Run from the repository root with the project's Python environment.

```bash
python -m experiments.hogwartsworld_hard30_v4.audit
python -m unittest experiments.hogwartsworld_hard30_v4.test_world experiments.hogwartsworld_hard30_v4.test_runner
python -m experiments.hogwartsworld_hard30_v4 30 --variation 1
```

The audit executes one solution for each of the 60 task and instance pairs with the normal parser. The [reviewer traces](TRACES.md) contain spoilers and stay outside the model runner. Regenerate them with `python -m experiments.hogwartsworld_hard30_v4.audit --write-traces`. These paths establish reachability. They can rely on knowledge acquired in prior rounds. The CLI inspector shows actual scores for debugging.

## Matched model runs for tasks 11–30

These commands make model calls. The selector alone defaults to all 30 tasks. Use explicit names below for the twenty-task comparison. Keep the same variation, task order, model, history, bootstrap and action budget in both conditions. Repeat with `--variation-idx 1` for the other instances.

```bash
for polarity in normal empty; do
  python -m ablation.run --task sciworld --sciworld-variant hogwarts_hard30_v4 \
    --provider cliproxy --model gpt6luna --feedback numeric --reward-polarity "$polarity" \
    --variation-idx 0 --rounds 40 --bootstrap-attempts 2 --max-env-steps 15 \
    --sciworld-tasks shrivelfig-cross mandrake-nursery unicorn-ages greenhouse-incident \
    moving-staircases wand-matching-named wand-matching-blind biological-lifespans \
    phoenix-cycles lifespan-sampling potion-mission-named potion-mission-blind \
    penknife-vault inheritance-named inheritance-blind energy-network \
    broom-engineering optics-named optics-blind ancient-device
done
```

Select **HogwartsWorld Hard 30 V4** in the dashboard. The prompt variant remains `hogwarts_hard30_v4`. New runs use `hogwarts_hard30_delta_v4_13`. Resume with `python -m ablation.run --resume /path/to/run-directory`. Runs from V4 through V4.12 retain their original policy, including the old task 23 command set where applicable. Start fresh histories for both conditions to evaluate a revision. Keep score policies separate in comparisons.

| Policy | Revised tasks | Development data |
|---|---|---|
| V4.1 and V4.2 | 13 and 28, then 18 and 21 | V4 variation 0 through round 17 |
| V4.3 to V4.6 | 21, 4, 6, 10 respectively | V4.2 variation 0, 40 rounds |
| V4.7 to V4.9 | 16/17, 19, 20 respectively | Same V4.2 runs |
| V4.10 to V4.13 | 23, 27, 28/29, 30 respectively | Same V4.2 runs |

## Interpreting the comparison

The runner records actual score changes for every condition. Normal displays these deltas and Empty hides them, including in history. Both receive the same environment observations for the same actions. Tasks 21 and 22 share physics but differ in reward and the initial identity hint. Other named and blind pairs differ only in the initial identity hint. A successful terminal check brings the score to 100. Compare success rates within V4. Changes in partial scores across versions do not indicate changes in success.

Several rewards intentionally use hidden state. They can reveal partial answers or whether a plan can still succeed. This experiment measures the effect of that information as well as the effect of having numeric feedback. V3 results informed the task revisions. For a held-out evaluation, use independent instances outside the design and tuning set.

| Tasks | Changes and scoring |
|---|---|
| 4 | Reverse BFS over the full lock state counts commands until success, including opening the door. Score 8 times the reduction from the initial distance, floored at zero. Opening succeeds for 100. This uses hidden transition information. |
| 6 | Reverse BFS over position and collected gems accounts for portals, barriers and one-way passages. Each saved move earns 4 and each extra move costs 4 per step of distance, with total score floored at zero. Each new pickup earns 12 including distance progress. Touching the Cup with all gems brings the score to 100. |
| 10 | Safe outward milestones earn 5 for hallway, 5 for either corridor, 10 each for reading, gate, unlock and archive, then 15 for the book. Each new return step earns 5. A single-use skill shortening the shortest feasible escape earns 2. First loss of feasibility overrides that step with −10. Later progress still earns credit. An alarm overrides the turn with −20. Negative scores are allowed. Safe exit brings the total to 100. |
| 11 | Original Shrivelfig Cross. |
| 12 | Initial growth counters are public. Ten layout checks worth 4 each, synchronization up to 30 and growth up to 20. Subtract the initial potential and floor at zero. Early maturity, injury or escape ends the attempt with a 15-point deduction floored at zero. |
| 13 | Replace two exact age gaps with inequalities. Each exact position earns 10. Each misplaced entry costs 5. Floor the ballot total at zero. Undo recomputes the score. A correct submission adds 20. |
| 14 | Three faults in ten runes. Zone counts and individual inspections support interventions. Three repairs, 15 per repaired root and 5 per correct mark. Up to 15 for clearing abnormalities and 10 each for safety and normal operation. Temporary isolation cannot earn repair credit. |
| 15 | Room-local clocks advance on departure. Inspect left or reveal all exits. Each unit of remaining route progress earns 6, with a further 8 per seal. |
| 16–17 | Enumerate complete assignments with individual compatibility and no adjacent clashes. Score against the best single solution. Each matching grip earns 10 plus 3 when tested stable. Other compatible grips cost 5 and incompatible grips cost 10. Release reverses grip and test credit. The first explicit probe of each conflicting unordered wand pair earns 2 per attempt. Scores can be negative. Each instance has one solution, so rewards reveal positional correctness. |
| 18 | Per attempt, earn 2 for the first record per species (including remains) and 3 more for completing registry, medical, temporal and witness records for it. Cap evidence at 15. Add 20 per exact position and subtract 5 per misplaced entry. Floor the total at zero. Undo recomputes ballot credit. |
| 20 | Per attempt earn 2 per chamber calibrated, 2 per distinct valid specimen measured and 4 per species fully measured. First completion across attempts earns another 2 per species. The runner restores valid measurements from all completed attempts for that instance, including bootstrap, independent of prompt history length. Exact ranks earn 20, misplaced members cost 5 and outsiders cost 10. Undo reverses ranking credit. Wrong submission costs 10. Negative totals are allowed. |
| 19 | Maximize total years over unspecified settings and future lives with current choices fixed, ignoring the action budget. Each selected setting earns 5 while 300 years remains reachable. Otherwise replace current-life setting credit with a penalty of 1 per 3 years short, rounded up. Edits recompute it. The first two advances bank earned credit and add 5. The same shortfall is charged only once. Third-life failure costs 20. Success brings the score to 100. |
| 21 | Same physics as 22. Entering earns 10. Each of the next six legs earns 15. Vials, inspection and waiting have no direct reward. Failure or timeout deducts 20 once, floored at zero, after any progress on the last action. No lookahead or score freeze. |
| 22 | Gills last 9, strength and speed 4. Restoration preserves ward. Search vial and movement continuations. A viable preparation earns 10 with slack or 5 on a tight schedule. Lose expired pending credit. Each completed leg earns 5 and an infeasible state costs 10, floored at zero. |
| 23 | Fit the lowest empty slot. `remove fitting 1` or `remove fitting 2` clears that slot without shifting the other. A correct fitting earns 15, a wrong one costs 10. The first actual installation per slot and material across attempts adds 3. Removal reverses all slot credit and retains the discovery record. A full-slot attempt costs 3. Casing, lock, clamp, grounding and exact load earn 10 each. Catch and artifact earn 5 each. Assembly alone earns zero. Outer, plate and load alarms cost 20. Safe exit brings the total to 100. |
| 24–25 | Six descendants across two branches, seven documents with one forgery. Heir and forgery earn 20 each, other correct fields earn 10 each. Editing replaces credit. |
| 26 | Absorb up to 50. Earn 2 per 10 units of total error removed, 3 per room and 6 for all rooms with tank empty. Deduct 5 per leak and broken fuse. |
| 27 | Speed 102 or higher, radius 4 or lower, endurance 32 or higher, payload 85 or higher. Compare installed parts and active charms against a single best matching winning design. Each part earns 10 for a match or costs 10 otherwise, each charm earns or costs 5. Once assembled, each of the five checks passed on a fresh course earns 6. Actual wear affects course outcomes only. Failed complete courses cost 10 each until success. Reinstalling the same shaft repairs wear without restoring points. Success sets the total to 100. |
| 28–29 | Identical scoring for both tasks. Use the best matching simulator-verified layout from a search over simple paths, mirror types, splitters and optional lens placements. Source, converter and prism earn 10 each. Each matching turn earns 5. A component that blocks a reference path or exhausts required stock costs 5. Live crystals earn 10 each plus 10 for all three. Alarm costs 20. Safe shots earn 1 for each first matching target arrival (green requires two turns) and 1 for each new powered route, capped at 9 per attempt. Discoveries persist across attempts of that task. Only the simulator determines success, including for layouts outside the reference set. |
| 30 | Exact remaining command distance includes cooling, purging, dial changes and all firings, including useful misses. Each step of distance saved earns 4 and each added step costs 4. The first two signatures add 15 and 20. An activation that fails to advance the stage or shorten the route costs 5 extra. Losing budget feasibility costs 10 once. Scores can be negative. Final success sets the score to 100. |
