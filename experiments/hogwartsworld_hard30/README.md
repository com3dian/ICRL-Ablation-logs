# HogwartsWorld Hard 30

Hard 30 keeps the first ten tasks from [Hard 10](../hogwartsworld_hard10/README.md) unchanged and adds twenty tasks based on the themes of HogwartsWorld 100% tasks 11–30. Each task has two fixed instances. Use variation indices 0 and 1 in separate runs. Other indices repeat modulo two. Resetting restores all objects and hidden rules. Knowledge can carry over through the runner's history of that task only.

## Check solvability offline

Run with the repository's Python 3.12 environment from the project root.

```bash
python -m experiments.hogwartsworld_hard30.audit
python -m unittest experiments.hogwartsworld_hard30.test_world experiments.hogwartsworld_hard30.test_runner
python -m experiments.hogwartsworld_hard30 26 --variation 1
```

The audit executes one complete solution per instance with the normal command parser, transitions and limit. It rejects early termination, invalid commands or a final score below 100. The inspector prints true scores for debugging. The [reviewer traces](TRACES.md) contain solutions and are never included in the model prompt. Regenerate them with `python -m experiments.hogwartsworld_hard30.audit --write-traces`.

The reference routes can use information from earlier attempts. They establish reachability within 15 actions, not first-attempt success or equal difficulty across tasks. Only task 30 has a tested 12-action minimum across both instances.

## Run an experiment

These examples make model calls. The complete run uses 40 measured rounds and the existing default of two bootstrap attempts. At 15 turns per episode the maximum is 18,900 responses per condition and variation before retries.

```bash
python -m ablation.run --task sciworld --sciworld-variant hogwarts_hard30 \
  --provider cliproxy --model gpt6luna --feedback numeric --reward-polarity normal \
  --variation-idx 0 --rounds 40 --max-env-steps 15
```

To run **only the new twenty tasks**, pass their names. The samples option alone selects a prefix.

```bash
python -m ablation.run --task sciworld --sciworld-variant hogwarts_hard30 \
  --provider cliproxy --model gpt6luna --feedback numeric --reward-polarity empty \
  --variation-idx 0 --rounds 40 --max-env-steps 15 \
  --sciworld-tasks  shrivelfig-cross mandrake-nursery unicorn-ages greenhouse-incident \
  moving-staircases wand-matching-named wand-matching-blind biological-lifespans \
  phoenix-cycles lifespan-sampling potion-mission-named potion-mission-blind \
  penknife-vault inheritance-named inheritance-blind energy-network \
  broom-engineering optics-named optics-blind ancient-device
```

Compare `normal`, `empty`, `flipped` and `random` with the same task list, variation, model, history, budget and bootstrap count. The runner records true score changes. Empty removes scalar feedback from the prompt and previous attempts. The agent can check its answer from the environment evidence and the final outcome. No self-assessment calls or extra evaluation metrics are used. Select HogwartsWorld Hard 30 on the dashboard. Resume with `python -m ablation.run --resume /path/to/run-directory`. Protocol fields are `hogwarts_hard30_v2` and `hogwarts_hard30_delta_v2`.

Start a fresh run for this revision. Earlier Hard 30 checkpoints use incompatible tasks and reward rules.

## Reviewer guide to tasks 11–30

References to magic, calendars and physical constants below describe simulation rules. Named and blind pairs share the exact same observations, commands and scoring after the initial identity hint. The four pairs should be compared at the same variation.
The revision labels below describe individual designs. All use the same v2 runner protocol. Scores are out of 100. A successful terminal check brings the score to 100. The normal reward is the change in score, so undoing progress can produce negative feedback.

| ID | Design | Evidence available without reward | Partial credit |
|---|---|---|---|
| 11 | V3 Shrivelfig | Track seed treatment and storage, check deep purple juice and certify toxin-free fruit after 24 hours. | 15, 30, 45, then 20 more for a clean test |
| 12 | V3 Nursery | Compare five plants’ cycles and neighbor effects. Time the night and treatments so all five meet the target together. | 15 per qualifying plant |
| 13 | V3 Unicorn ages | Reconcile physical signs with the diary and records before ranking eight animals. | Rounded percentage of 28 correctly ordered pairs |
| 14 | V3 Greenhouse | Restart and isolate faults. Use delayed readings to check both safety and full operation, then identify two root causes. | 20 per operating check and 15 per correct cause |
| 15 | V2 Moving stairs | Track the two rotation periods and seal inventory. Collect three seals and reach the exit. | 20 per seal |
| 16–17 | V3 Wands | Check six bonds and test group compatibility. Individual matches can conflict in the group. | 10 per stable bond and 10 for all six |
| 18 | V3 Biological lifespan | Reconcile time loops, suspension and rejuvenation. Verify the ranking under every possible wake date. | 25 per correct position |
| 19 | V2 Phoenix | Track lifespan and ash across three lives. Reach 300 years in total. | Per life, one point per four full years up to 30 |
| 20 | V2 Sampling | Calibrate the chambers, compare samples across trials and check the ordered shortlist. | 20 per correct member and 10 per correct position |
| 21–22 | V3 Potion mission | Use onset and interaction reports to time the dive, relic retrieval and return. | Milestones at 15, 35, 55, 70 and 80 |
| 23 | V3 Vault | Track spring timing, tool state and counterweight before taking the object and escaping. | 10, 25, 45, then 15 each for balance and retrieval |
| 24–25 | V3 Inheritance | Resolve aliases, identify the forged document and reconstruct missing links across four generations. | Six fields worth 25, 10, 15, 20, 15 and 15 |
| 26 | V3 Energy network | Check eight room levels, an empty tank and three more hours of stability. Watch for fuse failures and leaks. | 8 per room, 12 for all eight, then 12 for an empty tank |
| 27 | V3 Broom | Compare test results for speed, turn radius, duration and load. Allow for wear during the full test. | 15 per passed requirement |
| 28–29 | V2+ Optics | Trace beam splits and losses, check all three receiver thresholds and avoid the alarm when opening the lock. | 20 per receiver and 20 for lighting all three |
| 30 | V3 Ancient device | Compare light, temperature and frequency with three target windows in order. Heat, residue and charge persist between activations. | 25 after the first signature and 55 after the second |
