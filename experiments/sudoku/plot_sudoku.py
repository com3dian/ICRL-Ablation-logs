"""Learning curves for the Sudoku ICRL runs (reward vs no reward).

Panels: solve rate per round (exploit solid, explore dashed), mean rule-satisfaction score
per round, and puzzles solved at least once so far. Only rounds finished for every puzzle are drawn.
Usage: python plot_sudoku.py <run_dir> [<run_dir> ...] --out sudoku_curves.png
Run dirs are recognised by name (_noreward).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDS = [("reward", "Reward (shown)", "#2a78d6"),
         ("noreward", "No reward", "#eb6834")]


def load(run_dir):
    by = {}
    for line in open(Path(run_dir) / "trajectories.jsonl"):
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            continue
        by.setdefault(x["puzzle"], {})[x["round"]] = x
    rounds = sorted({r for v in by.values() for r in v if all(r in w for w in by.values())})
    n = len(by)
    solve = {r: 100 * sum(by[q][r]["solved"] for q in by) / n for r in rounds}
    score = {r: sum(by[q][r]["total"] for q in by) / n for r in rounds}
    once = {r: 100 * sum(any(by[q][k]["solved"] for k in rounds if k <= r) for q in by) / n for r in rounds}
    return rounds, solve, score, once


def end_labels(ax, ends, gap):
    ends.sort(key=lambda e: -e[0])
    for k in range(1, len(ends)):
        ends[k][1] = min(ends[k][1], ends[k - 1][1] - gap)
    for y_true, y_lab, x_end, text in ends:
        ax.annotate(text, (x_end, y_true), xytext=(x_end + 1, y_lab), textcoords="data",
                    va="center", fontsize=9, color="#3d3d3a", annotation_clip=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--out", default="sudoku_curves.png")
    p.add_argument("--title", default="Sudoku (20 blanks), Qwen4-35B-A3B, 100 puzzles")
    a = p.parse_args()
    data = {("noreward" if "_noreward" in Path(d).name else "reward"): load(d) for d in a.run_dirs}
    last = max(max(v[0]) for v in data.values())
    xmax = max(10, last + 1)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9a9a95", "axes.labelcolor": "#3d3d3a", "xtick.color": "#6b6b66",
                         "ytick.color": "#6b6b66"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    panels = [(axes[0], "solve", "Solve rate (%)", "Solve rate per round (solid = exploit, dashed = explore)", (0, 100)),
              (axes[1], "score", "Mean score (0-100)", "Mean rule-satisfaction score per round", (50, 100)),
              (axes[2], "once", "Solved at least once so far (%)", "Solved at least once", (0, 100))]
    for ax, kind, ylabel, sub, ylim in panels:
        ends = []
        for cond, label, color in CONDS:
            if cond not in data:
                continue
            rounds, solve, score, once = data[cond]
            if kind == "once":
                ax.plot(rounds, [once[r] for r in rounds], color=color, lw=2, label=label)
                ends.append([once[rounds[-1]], once[rounds[-1]], rounds[-1], f"{once[rounds[-1]]:.0f}%"])
                continue
            series = solve if kind == "solve" else score
            ex = [r for r in rounds if r % 2 == 1]
            xp = [r for r in rounds if r % 2 == 0]
            ax.plot(ex, [series[r] for r in ex], color=color, lw=2, label=f"{label} (exploit)")
            ax.plot(xp, [series[r] for r in xp], color=color, lw=1.2, ls=(0, (3, 2)), alpha=0.8,
                    label=f"{label} (explore)")
            fmt = "{:.0f}%" if kind == "solve" else "{:.1f}"
            ends.append([series[ex[-1]], series[ex[-1]], ex[-1], fmt.format(series[ex[-1]])])
        end_labels(ax, ends, 5 if ylim[1] - ylim[0] == 100 else 2.5)
        ax.set_title(sub, loc="left", fontsize=10, color="#3d3d3a")
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_xlim(0, xmax)
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    title = a.title + ("" if last >= 50 else f"  (in progress: rounds 0-{last})")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color="#1f1f1d")
    fig.tight_layout(rect=(0, 0, 0.98, 0.95), w_pad=5)
    fig.savefig(a.out, dpi=150)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
