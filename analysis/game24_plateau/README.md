# When do Game24 solve rates level off?

Only normal Game24 reached a statistically supported plateau in both exploitation curves under the chosen rule. Its paired mean difference was **+1.10 percentage points** (95% bootstrap interval −2.17 to +4.11). A plateau gap for all four games cannot yet be estimated.

## Exploitation

Each entry under a condition gives the fitted breakpoint round and whether the subsequent slope passed the flatness test. Means use the same odd rounds for both conditions, strictly after the later breakpoint. Gaps are with minus without reward in percentage points.

| Game | With reward | Without reward | Rounds | Mean with | Mean without | Gap [95% interval] |
|---|---|---|---|---:|---:|---:|
| Normal | 9, flat | 9, flat | 11–49 | 97.35% | 96.25% | +1.10 [−2.17, +4.11] |
| Hidden rule | 15, uncertain | 9, flat | 17–49 | 23.18% | 3.71% | +19.47 [+12.37, +26.75] |
| Explicit base 7 | 23, rising | 29, uncertain | 31–49 | 54.20% | 45.10% | +9.10 [−0.002, +18.50] |
| Swapped operators | 31, uncertain | 21, uncertain | 33–59 | 62.00% | 54.93% | +7.07 [+1.80, +16.00] |

Equally weighting games, the mean post-breakpoint difference was **+9.19 points** (59.18% versus 50.00%). Restricting all games to the original 51 rounds and refitting gives **+8.39 points**. The swapped-operator gap falls to +3.89 points over rounds 33–49. These descriptive differences depend on the observation window. For example, the explicit base 7 reward curve was still gaining 1.21 points per exploitation iteration. The hidden-rule reward curve was declining by 0.37 points per iteration, with a 90% interval from −0.97 to −0.02.

![Exploitation curves](exploit.png)

## Exploration

No pair met the plateau criterion. The equally weighted post-breakpoint gap was +2.76 points.

| Game | With reward | Without reward | Even rounds | Mean with | Mean without | Gap |
|---|---|---|---|---:|---:|---:|
| Normal | 28, uncertain | 20, uncertain | 30–50 | 31.91% | 22.00% | +9.91 |
| Hidden rule | 28, flat | 8, uncertain | 30–50 | 3.09% | 4.36% | −1.27 |
| Explicit base 7 | 10, uncertain | 8, flat | 12–50 | 4.25% | 4.85% | −0.60 |
| Swapped operators | 24, uncertain | 18, uncertain | 26–60 | 36.33% | 33.33% | +3.00 |

![Exploration curves](explore.png)

## Method and limitations

Run `python -m analysis.game24_plateau.run` from the repository root with NumPy and Matplotlib. The script reads the archived snapshot of logged outcomes for 100 puzzles per run via the existing probe reader. It uses normal defd619d/a16e9f9d, hidden 44625992/44649463, explicit 44980525/44980524, and swapped 45002553 tasks 0/1 extended by 45034573. It checks puzzle alignment and agreement with the original swapped run. No model calls are needed.

For each phase and condition, fit a continuous two-line regression by least squares over integer knots with at least five observations through the knot and at least five strictly after it. One iteration spans two original rounds. A forced knot is a candidate change in slope, not evidence that learning has ended. The estimate can land on the earliest allowed knot, as for normal Game24, so its exact timing is approximate.

Resample 100 whole puzzle trajectories with replacement 5,000 times (seed 222), keeping both conditions paired. Refit both knots and the comparison window in each replicate. Use a bootstrap equivalence criterion requiring the final slope and its central 90% interval to lie strictly inside ±0.5 percentage points per phase iteration. This is a practical tolerance, not proof of zero slope. At ±0.25 no exploitation pair qualifies. At ±1.0 normal and hidden qualify. Gap intervals use the central 95% of the paired differences without conditioning on a successful flatness test.

The intervals measure puzzle sampling uncertainty for one run pair per game. They omit run-to-run variation and are exploratory, with no multiple-testing adjustment. The original demonstration labels differed by condition and the swapped runs started 50 points apart. These comparisons alone do not isolate a causal feedback effect.

[Slopes and sensitivity checks](slopes.csv) · [Paired gaps and last-five comparisons](gaps.csv)
