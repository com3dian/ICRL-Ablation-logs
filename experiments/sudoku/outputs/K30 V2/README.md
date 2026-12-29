# K30 V2

[View the continuation through round 50 and the partial flipped run](continuation/).

GPT-6 Luna attempted 100 Sudoku puzzles with 30 blanks per puzzle. Each reasoning setting used its own shared round 0. Odd rounds prompted exploitation and even rounds after round 0 prompted exploration.

These runs stopped early. Solve rates below cover the last complete round in each run. The partial column counts saved attempts from the following round.

| Reasoning | Feedback | Last full round | Solve rate | Partial |
|---|---|---:|---:|---:|
| none | [numeric](none/numeric/summary.json) | 26 | 12% | 56 |
| none | [empty](none/empty/summary.json) | 27 | 10% | 12 |
| none | [flipped](none/flipped/summary.json) | 26 | 7% | 39 |
| none | [random](none/random/summary.json) | 26 | 10% | 54 |
| none | [fr](none/fr/summary.json) | 26 | 8% | 12 |
| low | [numeric](low/numeric/summary.json) | 10 | 98% | 76 |
| low | [empty](low/empty/summary.json) | 10 | 93% | 0 |
| low | [flipped](low/flipped/summary.json) | 7 | 97% | 38 |
| low | [random](low/random/summary.json) | 10 | 92% | 7 |
| low | [fr](low/fr/summary.json) | 9 | 93% | 78 |

Each folder contains the run settings, round summaries, full saved outputs, per-puzzle trajectories and request usage in log order. The seed folders contain the shared first attempts. The trajectories include partial rounds that may be absent from the full outputs. The French condition is labeled `fr`. The low-reasoning random run logged one more request than saved follow-up attempts. Compressed files use gzip.
