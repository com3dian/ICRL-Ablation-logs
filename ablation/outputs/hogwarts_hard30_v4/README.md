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
