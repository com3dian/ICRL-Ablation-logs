# K30 V2 continuation

These five runs continued the [low-reasoning checkpoints](../low) on Cliproxy. Each condition retained its original answers and feedback history. The switch occurred at different rounds across conditions and sometimes within a round. Each config records the first Cliproxy round for each puzzle.

| Feedback | First Cliproxy round | Last full round | Solve rate | Last five full rounds |
|---|---:|---:|---:|---:|
| [numeric](numeric/summary.json) | 11–12 | 50 | 99% | 98.2% |
| [empty](empty/summary.json) | 11 | 50 | 87% | 89.2% |
| [flipped](flipped/summary.json) | 8–9 | 37 | 57% | 55.8% |
| [random](random/summary.json) | 11–12 | 50 | 92% | 90.4% |
| [fr](fr/summary.json) | 10–11 | 50 | 84% | 85.8% |

Four runs completed round 50. The flipped run stopped after 98 of 100 puzzles in round 38. Its trajectory file retains those attempts. Its summary and averages end at round 37.

Each folder contains the full combined history. The usage file covers only the continuation, in request log order. Earlier usage is in the corresponding [original folder](../low). The French condition is labeled `fr`. Compressed files use gzip.
