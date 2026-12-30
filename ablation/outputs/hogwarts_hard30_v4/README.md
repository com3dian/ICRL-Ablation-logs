# Hogwarts V4 snapshot, 2026-12-30

Slurm array 45286488 ran numeric and empty feedback on 20 tasks. Both snapshots include rounds 0–17 and may include later attempts. Each compressed event log ends at the byte offset recorded in its checkpoint.

To restore the event logs for analysis, run this from this directory in a fresh checkout.

```sh
find gpt6luna -name events.jsonl.gz -exec gzip -dk {} +
```
