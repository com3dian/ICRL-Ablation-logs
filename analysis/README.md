# Game24 reward prediction and convergence

Start with the **4,280 ratings** from Slurm job 45055218 on 22 December 2026. GPT-6 Luna predicted the reward for 20 saved no-feedback answers per round. Each prediction used a fresh prompt containing the puzzle, candidate and visible rules. The sampled answers came from all 51 rounds of four games, plus 10 additional rounds of the swapped-operator game. The earlier 80-answer pilot used a balanced sample and is kept separate.

| What you need | File |
|---|---|
| Model replies, prompts, sampled answers and logged scores | [Main ratings JSONL](game24_probe/all_rounds_seed222_n20/ratings.jsonl) |
| Mean absolute error, signed bias and exact matches by game, phase and round | [Reward errors CSV](game24_probe/all_rounds_seed222_n20/reward_error.csv) |
| Per-condition breakpoints, slopes and flatness tests | [Slope estimates](game24_plateau/slopes.csv) |
| Paired solve rates, gaps and intervals | [Gap estimates](game24_plateau/gaps.csv) |
| Matched reward errors and solve-rate gains | [Four-game comparison](game24_plateau/relationship.csv) and [scatter plot](game24_plateau/relationship.png) |
| Learning curves, assumptions and interpretation | [Convergence report](game24_plateau/README.md) |
| Pilot and sampling procedure | [Probe notes](game24_probe/README.md) |

## Reading the results

The JSONL key is (env, round, id). The id identifies the puzzle within a game. The fields total and predicted_reward are the logged and predicted rewards on a 0–19 scale. The error field is their absolute difference. The solved field records logged puzzle success, independent of the model's first reply integer. The second integer is the predicted reward. The grader used GPT-6 Luna via Cliproxy, temperature 0, reasoning effort none and a 1,000-token completion budget.

In reward_error.csv select a numeric round for per-round data or round=all for summaries. The rounds column separates the extension. Odd rounds are exploitation and even rounds are exploration. The normal game uses a model judge for reward while custom games use programmatic evaluators. Prompted verification measures how well Luna can judge a supplied answer. It does not show what Luna inferred while generating that answer.

For the comparison, each game contributes one point. Use only exploitation rounds after both fitted breakpoints. The mean gap was +9.19 percentage points across games. Only normal Game24 met the flatness criterion under both conditions. Pearson r was +0.73 (two-sided permutation p = 0.33), dropping to −0.82 without the hidden-rule game. Four games cannot establish a general linear effect.

## Reproduce offline

Use Python 3.12 on Linux. Only the plotting and plateau scripts need NumPy and Matplotlib. From the repository root, run

```bash
python -m analysis.game24_probe.verify
python -m analysis.game24_probe.report
python -m analysis.game24_plateau.run
python -m analysis.game24_plateau.relationship
```

The first command validates the main ratings and recomputes the summary in a temporary directory. The second regenerates pilot tables. The last two recreate the figures and comparison tables. These commands require no API credentials or original LFS files. For a small checkout, use `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/com3dian/ICRL-Ablation-logs.git` and enter the repository.

[inputs.json.gz](game24_probe/inputs.json.gz) contains the rules and source records needed for sampling and paired resampling. Under sources, each run maps to rows of [puzzle id, round, question, answer, solved, total]. Reward-condition answers are omitted because only their solve flags are needed. The extended runs contain the full preceding history. Do not concatenate those overlapping rounds. Source logs came from logs/main at b802a5b and the explicit base-7 runs on logs/game24-hidden-rules at 8082a93. The optional snapshot exporter requires the original logs from both branches in the working tree.

To preview the archived sampling plan, run `python -m analysis.game24_probe.all_rounds --per-round 20 --seed 222`. For a **new paid run** on the original cluster use `PER_ROUND=20 SEED=223 sbatch jobs/game24_reward_error.sbatch`. A new seed keeps the archived checkpoint intact. The Slurm script expects the sibling ICRL-Ablation- environment and credentials.
