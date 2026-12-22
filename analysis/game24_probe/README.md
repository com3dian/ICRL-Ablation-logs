[Main 4,280-rating analysis and offline reuse instructions](../README.md)

# Game24 reward prediction pilot

GPT-6 Luna graded 20 saved no-feedback answers per game in fresh conversations through Cliproxy with reasoning effort none and temperature 0. The sample uses 10 logged solves and 10 failures from distinct puzzles per game, drawn from odd rounds 1–49 with seed 222. The grader saw the candidate, input, scoring rubric and available rule description. It saw no prior trials or scores. This measures prompted verification. It cannot establish which scores the solver inferred during play. Balanced sampling overrepresents rare successes in hidden Game24 and failures in normal Game24.

The solve-rate gap is reward minus empty, in percentage points across all 100 puzzles in each run. Round 49 is the last common exploitation round. Last five uses rounds 41, 43, 45, 47 and 49. Round 50 asks for different steps. See probe.py for run IDs and ratings.jsonl for exact prompts and replies.

| Game | Mean absolute error out of 19 | Exact totals | Correct solve judgments | Round 49 reward / empty | Gap | Last five gap | Round 50 gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | 3.65 | 3/20 | 15/20 | 95% / 93% | +2 | −0.4 | +19 |
| Hidden rule | 15.90 | 2/20 | 2/20 | 20% / 3% | +17 | +17.2 | +1 |
| Explicit base 7 | 0.95 | 17/20 | 19/20 | 62% / 45% | +17 | +11 | −4 |
| Base 7 with swapped operators | 0.45 | 17/20 | 20/20 | 61% / 59% | +2 | −0.4 | −2 |

Across four games, Pearson r between mean absolute error and the gap was +0.51 at round 49 (two-sided permutation p = 0.67), +0.73 over the last five exploitation rounds, and +0.03 at round 50. Excluding hidden rules changes the round 49 correlation to −0.37. Exact reward accuracy had r = −0.03 at round 49. The explicit base 7 cases show equally frequent exact predictions and very different gains. There is little evidence for a general relationship.

Interpret cautiously. Normal Game24 uses a model judge for reward and a separate expression checker for solves. The variants use programmatic evaluators with different parsing and validity checks. Worked examples included reward labels only in reward runs. Round-zero gaps were +1, −2, −11 and −50 points respectively. The separate swapped-operator extension (45034573) reached 68% versus 56% at round 59 and 38% versus 30% at round 60. The main table uses the same horizon for every game. Each game contributes one run pair, so the 80 ratings yield only four correlation points.

Run `python analysis/game24_probe/report.py` from the repository root to reproduce the tables offline. The latest exploitation sensitivity calculation uses the observed 12-point extension gap. Run `python -m analysis.game24_probe.probe` to recreate the sample and rates from the logs. Only the optional `--live` flag makes API calls for missing ratings.

## All-round reward error job

From the repository root, run `sbatch jobs/game24_reward_error.sbatch`. To preview the sample without API calls, run `bash jobs/game24_reward_error.sbatch --dry-run`. Set `PER_ROUND=5` or `SEED=123` before sbatch to override defaults of 10 and 222.

Each no-reward round is sampled uniformly without replacement, independently of solve status. Puzzles can recur across rounds. The model sees the same grading prompt as in the pilot. There are 510 answers per environment in rounds 0–50 and 100 additional swapped-operator answers in rounds 51–60. Round 0 is included in exploration. The 2,140 ratings use three concurrent requests by default. Retries may increase API calls.

Results appear in `analysis/game24_probe/all_rounds_seed222_n10/`. The job checkpoints every rating in `ratings.jsonl`. Resubmit the same command to resume. The CSV updates every 50 ratings and on completion. Check n before using partial results. The all-phase rows pool the sampled answers. MAE is the mean absolute difference between predicted and logged reward, bias is mean prediction minus logged reward, and exact_fraction is the fraction matching the logged reward. All scores use the original 0–19 scale. Extension results are separate. No correlations are calculated by this job.
