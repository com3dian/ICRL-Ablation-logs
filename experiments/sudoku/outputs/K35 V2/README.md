# K35 Sudoku · low reasoning effort

GPT-6 Luna attempted the same 100 puzzles with 35 blanks per puzzle. All five conditions replayed the same round 0 (17% solved). Rounds 0–30 used OpenAI and rounds 31–50 used Cliproxy, retaining each puzzle's history. The backend change complicates comparisons across that boundary.

| Feedback | Round 30 | Round 50 | Mean over rounds 41–50 | Solved at least once |
|---|---:|---:|---:|---:|
| [numeric](numeric/summary.json) | 71% | 71% | 72.2% | 73% |
| [empty](empty/summary.json) | 53% | 49% | 49.1% | 69% |
| [flipped](flipped/summary.json) | 50% | 39% | 39.9% | 69% |
| [random](random/summary.json) | 64% | 59% | 60.3% | 70% |
| [fr](fr/summary.json) | 67% | 63% | 59.2% | 75% |

Each condition includes its configuration, round summaries, log, full outputs and trajectories. The gzip-compressed usage logs follow request log order across jobs 45257751, 45257752, 45257856 and 45260607. Each folder includes the same shared seed usage, which should be counted once across conditions. The French feedback condition is labeled fr.

The usage logs contain 5,098 events for numeric and flipped, 5,099 for empty and random, and 5,100 for fr. All conditions have 5,100 trajectory records. Use trajectories for attempt counts.
