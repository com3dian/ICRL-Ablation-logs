# Hogwarts V4 snapshot, 2026-12-30

Slurm array 45286488 ran numeric and empty feedback on 20 tasks. Both snapshots include rounds 0–17 and may include later attempts. Each compressed event log ends at the byte offset recorded in its checkpoint.

To restore the event logs for analysis, run this from this directory in a fresh checkout.

```sh
find gpt6luna -name events.jsonl.gz -exec gzip -dk {} +
```

## Hogwarts V4.2, completed 2026-12-31

Slurm array 45295604 used code revision 48d3ac7 and shared first round [45295603](../shared_seeds/45295603/). Both runs completed 40 rounds on 30 tasks. The solve rate counts tasks scoring 100 in each round.

| Feedback | Run | Final round | Last five rounds |
| --- | --- | ---: | ---: |
| Normal | [cf9cc455](gpt6luna/numeric/20261230T205034Z-cf9cc455/) | 15/30 | 50.7% |
| Empty | [9dc7501d](gpt6luna/numeric/empty/20261230T205034Z-9dc7501d/) | 14/30 | 46.7% |

![V4.2 solve rate by round](hogwarts_v42_45295604_solve_rate_final.png)

## Hogwarts V4.14, completed 2026-12-31

GPT-6-Luna ran with low reasoning effort for 15 rounds on 30 tasks. Both branches used the same [reward-blind first round](../shared_seeds/45318332/). A score of 100 counts as a solve. The last column averages rounds 10–14.

| Feedback | Run | Final round | Last five rounds |
| --- | --- | ---: | ---: |
| Normal | [6c0fed7e](gpt6luna/numeric/20261231T213028Z-6c0fed7e/) | 19/30 (63.3%) | 57.3% |
| Empty | [9894c793](gpt6luna/numeric/empty/20261231T213028Z-9894c793/) | 18/30 (60.0%) | 56.7% |

Slurm array 45318373 ran V4.14 with local patches on revision 6ad8060. After requests exhausted the original 1,000-token completion limit, jobs 45318411 and 45318412 resumed with 4,000 tokens. Normal had completed 89 attempts and Empty had completed 118 at the change. The original configs retain the initial limit. The event logs record the change in `run_resume` and subsequent usage in `token_usage`. Concurrent attempts interleave within rounds. Group events by round and sample ID.

![V4.14 solve rate by round](hogwarts_v414_45318373_solve_rate_final.png)

## Terminal-only feedback

`--reward-polarity terminal` runs the full 30-task HogwartsWorld V4 suite by default. During an attempt the model gets the usual observations. Later attempts receive one total score per previous attempt, including attempts that reached the command limit. Event logs retain true step scores for analysis and store `null` in the step-level `shown_reward` field. Attempt-level `shown_reward` stores the true total.

Run the three conditions from the same checkout and with the same model settings.

```sh
for condition in normal empty terminal; do
  python -m ablation.run --task sciworld --sciworld-variant hogwarts_hard30_v4 \
    --provider cliproxy --model gpt6luna --feedback numeric \
    --samples 30 --rounds 15 --variation-idx 0 --bootstrap-attempts 0 \
    --max-env-steps 15 --max-tokens 4000 --reward-polarity "$condition" || exit
done
```

This command uses the scoring policy and model defaults from the checked-out code. The archived V4.14 runs used a local scoring patch and a shared round zero. The commands above generate round zero independently for each condition.

### Completed V4.14 terminal-only run

Slurm job 45318505 completed all 15 rounds on 30 tasks with GPT-6-Luna at low reasoning effort. It reused the same reward-blind round zero as Normal and Empty. The terminal branch used a 4,000-token completion limit for rounds 1–14 and up to 30 concurrent problems. The code used revision bcff337 with the same local V4.14 scoring patch.

| Feedback | Run | Final round | Last five rounds |
| --- | --- | ---: | ---: |
| Terminal | [ecdca09b](gpt6luna/numeric/terminal/20261231T222200Z-ecdca09b/) | 18/30 (60.0%) | 57.3% |
