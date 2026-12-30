# HogwartsWorld Hard 30 V4

Use `hogwarts_hard30_v4` for fresh V4 runs. The V3 selector stays `hogwarts_hard30`. Both versions support the same task names, numbers and 15-action budget. V4 keeps tasks 1–11 unchanged. Each task has two fixed instances, selected with variation 0 or 1. Reset restores the initial instance. History can carry over across attempts of that task.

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

Select **HogwartsWorld Hard 30 V4** in the dashboard. Resume a V4 run with `python -m ablation.run --resume /path/to/run-directory`. The prompt variant is `hogwarts_hard30_v4` and new runs use score policy `hogwarts_hard30_delta_v4_2`. Resuming `hogwarts_hard30_delta_v4` or `hogwarts_hard30_delta_v4_1` preserves the saved policy. Keep policies separate in comparisons. Tasks 13 and 28 (V4.1), then 18 and 21 (V4.2), were revised using variation 0 results through round 17. Start fresh histories to evaluate the revision.

## Interpreting the comparison

The runner records actual score changes for every condition. Normal displays these deltas and Empty hides them, including in history. Both receive the same environment observations for the same actions. Pairs 21/22 and 28/29 share their respective physics but now differ in reward and the initial identity hint. Other named and blind pairs differ only in the initial identity hint. A successful terminal check brings the score to 100. Compare success rates within V4. Changes in partial scores across versions do not indicate changes in success.

Several rewards intentionally use hidden state. They can reveal partial answers or whether a plan can still succeed. This experiment measures the effect of that information as well as the effect of having numeric feedback. V3 results informed the task revisions. For a held-out evaluation, use independent instances outside the design and tuning set.

| Tasks | Changes and scoring |
|---|---|
| 11 | Original Shrivelfig Cross. |
| 12 | Initial growth counters are public. Ten layout checks worth 4 each, synchronization up to 30 and growth up to 20. Subtract the initial potential and floor at zero. Early maturity, injury or escape ends the attempt with a 15-point deduction floored at zero. |
| 13 | Replace two exact age gaps with inequalities. Each exact position earns 10. Each misplaced entry costs 5. Floor the ballot total at zero. Undo recomputes the score. A correct submission adds 20. |
| 14 | Three faults in ten runes. Zone counts and individual inspections support interventions. Three repairs, 15 per repaired root and 5 per correct mark. Up to 15 for clearing abnormalities and 10 each for safety and normal operation. Temporary isolation cannot earn repair credit. |
| 15 | Room-local clocks advance on departure. Inspect left or reveal all exits. Each unit of remaining route progress earns 6, with a further 8 per seal. |
| 16–17 | Hidden adjacent clashes and pair probes. Each compatible grip earns 4, stable beam 2, quiet compatible pair 6. An extendible personal matching adds 3 per compatible grip. |
| 18 | Per attempt, earn 2 for the first record per species (including remains) and 3 more for completing registry, medical, temporal and witness records for it. Cap evidence at 15. Add 20 per exact position and subtract 5 per misplaced entry. Floor the total at zero. Undo recomputes ballot credit. |
| 20 | Immediate 10 for membership or 25 for correct position. Undo reverses credit. High-variance fixed samples and three uses per chamber. |
| 19 | Forecast years including optimal future cycles. Compare options using the average over currently unfilled controls in canonical order. Up to 5 per setting, 10 per non-final transition and 15 for accumulated years. The threshold stays 300. |
| 21 | Same physics and feasibility search as 22. While solvable, completed legs earn 5, 5, 5, 10, 10 and 5. Restoration earns 20, strength 15 and each other vial 3, once each. On losing feasibility, clear vial credit and freeze the previous leg total. Gameplay continues under the usual rules. |
| 22 | Gills last 9, strength and speed 4. Restoration preserves ward. Search vial and movement continuations. A viable preparation earns 10 with slack or 5 on a tight schedule. Lose expired pending credit. Each completed leg earns 5 and an infeasible state costs 10, floored at zero. |
| 23 | Discover two ordered fittings and a grounding rod. Inspect the spring and load. Earn 8 per correct slot, 8 for casing, 6 for catch and 10 per subsequent milestone. |
| 24–25 | Six descendants across two branches, seven documents with one forgery. Heir and forgery earn 20 each, other correct fields earn 10 each. Editing replaces credit. |
| 26 | Absorb up to 50. Earn 2 per 10 units of total error removed, 3 per room and 6 for all rooms with tank empty. Deduct 5 per leak and broken fuse. |
| 27 | Speed 102 or higher, radius 4 or lower, endurance 32 or higher, payload 85 or higher. Each dimension including structure earns up to 18. A failed course lists failed checks. Individual tests keep exact readings. |
| 28–29 | V3 ray physics, thresholds, logs and alarms. White sources earn 12 or 8. Both reward per-color progress and live activation. In 28 a prism at the entrance loses the source bonus. The nonpenetrating white source earns 8 for conversion at the entrance. An additional 8 requires progress on all three colors. Task 29 retains original V4 penetration and splitting bonuses. Local lookahead considers available mirrors and power for each ray independently. It does not guarantee simultaneous feasibility. |
| 30 | V3 physics. Search over viable configurations and remaining successful firings, including cooling and purging. The forecast excludes deliberate misfires. Each completed stage banks 30. Current alignment earns up to 25 including a bonus for fitting the remaining budget. |
