# HogwartsWorld Hard 10

Ten independent text environments for the existing reward ablation. The simulator uses Python's standard library. The runner uses the repository's ablation environment.

## Offline verification

Run from the repository root with Python 3.12.

```bash
python -m experiments.hogwartsworld_hard10.audit
python -m unittest experiments.hogwartsworld_hard10.test_world experiments.hogwartsworld_hard10.test_runner
python -m experiments.hogwartsworld_hard10 6 --variation 0
```

The interactive inspector prints true scores for debugging. The audit replays [reference commands](audit.py) through the same public interface the model uses. These commands are private to the offline checks. The runner never reads solutions. Use [the reviewer traces](TRACES.md) to inspect observations and deltas. A witness establishes reachability, and can rely on knowledge acquired over previous attempts. Its length is not necessarily optimal.

Each task has two deterministic instances, indexed by variation modulo two. Use indices 0 and 1 in separate runs. Larger indices repeat them. Some pairs share parts of their solution. Keep the index, task order, model, history, budget and bootstrap count matched across conditions. Each reset restores the same instance and only that task's history carries over. Successful completion is worth 100. At timeout the agent keeps earned credit. A command always costs a turn, including unknown or ineffective actions.

## Model runs

The following example makes provider calls. Use the provider configuration in the [root README](../../README.md).

```bash
python -m ablation.run --task sciworld --sciworld-variant hogwarts_hard10 \
  --provider cliproxy --model gpt6luna --feedback numeric \
  --reward-polarity normal --variation-idx 0 --rounds 40 --max-env-steps 15
```

Default selection includes all ten tasks and two additional bootstrap attempts per task. Add `--sciworld-tasks rune-lock triwizard-maze` to select a subset. For a smoke test use `--samples 1 --rounds 1 --bootstrap-attempts 0`. A full single-condition run can use 6,300 responses before retries.

Repeat with `empty`, `flipped` or `random` in place of `normal`. The logged true reward is the change in score. The empty condition removes displayed rewards from both current and historical prompts. The same environmental observations remain available, including the final observation in subsequent history. No extra self-assessment calls or metrics are added.

Runs are stored under `ablation/outputs/hogwarts_hard10/` and listed as HogwartsWorld Hard 10 in the dashboard. Resume with `python -m ablation.run --resume /path/to/run-directory`. Protocol fields are `hogwarts_hard10_v1` and `hogwarts_hard10_delta_v1`.

## Reviewer guide

| ID | CLI name | What the agent can verify | True scoring |
|---|---|---|---|
| 01 | invisibility-potion | Observe disappearance, wait ten minutes, cancel and inspect the apple for damage. Ten ingredients include misleading changes of color and size. | 30 for concealment, 30 for duration, 40 for an intact result after both. |
| 02 | mandrake-cultivation | Observe stages, soil, leaves and roots. Juvenile repotting, sunlight and feeding matter. Flooding, mistimed feeding and repeated charms can cause permanent damage. Harvest reveals cry quality. | 20 each for juvenile and ripening stages, 20 for mature healthy roots, 15 for green leaves, 25 for full health. |
| 03 | three-horcruxes | Twelve artifacts, four tests, dirty wand and wilting flower. Pool evidence across attempts. Select three and commit once. A failed ritual reveals only that a fragment remains. | 100 for the complete set, otherwise zero. |
| 04 | rune-lock | Six seals with state-dependent toggles, rotating pairs of usable runes and delayed red rebound. Observe lit seals after each action. Open the dark door. | 15 per currently dark seal, 10 for opening. Search rules out all monotone solutions. |
| 05 | poison-diagnosis | Deduce three of ten fictional toxins from symptoms, aura bands and crystal traces. Apply the handbook priority rule. Charms only mask signs. Verify stability for three ten-minute waits and discharge. | Cumulative 15, 35, 50 for successive neutralizations, 100 after stable discharge. |
| 06 | triwizard-maze | Learn a local-view 7×7 map with two portal pairs, three barriers, two one-way edges and a snare. Check inventory and touch the Cup. | 20 per gem and 40 for escape. |
| 07 | time-turner | Six faults, eight dial settings. Servicing can erase calibration or break the glass. Check direction, duration, return and a single intact original before submission. | 15 for flow, 15 for past, 20 for duration, 20 for return, 30 for verified submission. Lost conditions remove credit. |
| 08 | creature-care | Ten portions for five animals across two meals. Check diets, interactions, spoilage, timing and animal behavior. Inspect each animal's condition at night. | Night only. 15 per healthy animal plus 25 for all five. |
| 09 | ritual-circle | Five tablets of three statements each, including conditional and exclusive relations. One tablet is entirely false. Check all constraints before activating the barrier. | Complete arrangements earn 10 per correct position or 100 for all eight. Incomplete activation earns zero. |
| 10 | restricted-section | Three patrols, single-use gear and a changing return route. Observe adjacent guards. After pickup, west closes, Filch reverses and the book chimes every other turn. Return undetected. | 15 each for safely reaching reading room, gate and archive, 20 for safe pickup and 35 for escape. |

Tests search the lock, maze and patrol tasks, enumerate all 40,320 artifact permutations per instance, check valid meal allocations and replay failures. The CLI test uses a mock provider, real prompts and temporary logs. Model difficulty and differences between feedback curves require actual model runs.
