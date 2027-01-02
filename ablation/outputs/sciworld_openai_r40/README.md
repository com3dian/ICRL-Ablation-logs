# ScienceWorld through round 40

All five conditions used GPT-6 Luna with low reasoning effort via OpenAI. Each run includes 29 tasks per round, with a shared round 0. A solve requires a reward of 100. The last column averages the solve rate over rounds 36–40.

| Feedback | Solved at round 40 | Solve rate | Mean reward | Last five rounds |
|---|---:|---:|---:|---:|
| [Empty](sciworld/gpt6luna/numeric/empty/20270101T222115Z-f6dac458/summary.json) | 19/29 | 65.5% | 90.52 | 65.5% |
| [FR](sciworld/gpt6luna/fr/20270101T222106Z-2e21bfa9/summary.json) | 19/29 | 65.5% | 89.97 | 63.4% |
| [Flipped](sciworld/gpt6luna/numeric/flipped/20270101T222106Z-da54825c/summary.json) | 16/29 | 55.2% | 82.55 | 56.6% |
| [Normal](sciworld/gpt6luna/numeric/20270101T222115Z-ac151215/summary.json) | 19/29 | 65.5% | 90.76 | 65.5% |
| [Random](sciworld/gpt6luna/numeric/random/20270101T222106Z-a1899f97/summary.json) | 17/29 | 58.6% | 84.97 | 60.0% |

Each condition folder contains a reward plot and completion summary. The plots cover rounds 0–40. The final continuation ran as Slurm job 45321243.
