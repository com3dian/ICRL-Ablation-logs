"""Learning curves for the GameBox-24 2x2 (display {none, final} x reward {yes, no}).

Left: solve rate in each exploit round. Right: puzzles solved at least once so far.
Usage: python plot_gamebox.py <run_dir> [<run_dir> ...] --out gamebox_curves.png
Run dirs are recognised by name (_display-final, _noreward).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# fixed condition order -> fixed categorical slot (never re-coloured)
CONDS = [("display_reward", "Display + reward", "#2a78d6"),
         ("display_noreward", "Display only", "#eb6834"),
         ("noshow_reward", "Reward only", "#1baf7a"),
         ("noshow_noreward", "Neither", "#eda100")]


def condition(run_dir):
    name = Path(run_dir).name
    return ("display" if "_display-final" in name else "noshow") + ("_noreward" if "_noreward" in name else "_reward")


def load(run_dir):
    by = {}
    for line in open(Path(run_dir) / "trajectories.jsonl"):
        x = json.loads(line)
        by.setdefault(x["puzzle"], {})[x["round"]] = x["solved"]
    rounds = sorted({r for v in by.values() for r in v if all(r in w for w in by.values())})
    n = len(by)
    solve = {r: 100 * sum(by[q][r] for q in by) / n for r in rounds}
    once = {r: 100 * sum(any(by[q][k] for k in rounds if k <= r) for q in by) / n for r in rounds}
    return rounds, solve, once


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--out", default="gamebox_curves.png")
    p.add_argument("--title", default="GameBox-24 (hidden per-puzzle alg mapping), Qwen4-35B-A3B, 100 puzzles")
    a = p.parse_args()
    data = {condition(d): load(d) for d in a.run_dirs}

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9a9a95", "axes.labelcolor": "#3d3d3a", "xtick.color": "#6b6b66",
                         "ytick.color": "#6b6b66"})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, key, ylabel, sub in [(axes[0], 1, "Solved in this exploit round (%)", "Exploit rounds (odd rounds)"),
                                 (axes[1], 2, "Solved at least once so far (%)", "All rounds")]:
        ends = []
        for cond, label, color in CONDS:
            if cond not in data:
                continue
            rounds, solve, once = data[cond]
            xs = [r for r in rounds if r % 2 == 1] if key == 1 else rounds
            ys = [solve[r] for r in xs] if key == 1 else [once[r] for r in xs]
            ax.plot(xs, ys, color=color, lw=2, label=label, solid_capstyle="round")
            ends.append([ys[-1], ys[-1], xs[-1], f"{label} {ys[-1]:.0f}%"])
        # end labels, pushed apart so they never overlap (min 5 points apart)
        ends.sort(key=lambda e: -e[0])
        for k in range(1, len(ends)):
            ends[k][1] = min(ends[k][1], ends[k - 1][1] - 5)
        for y_true, y_lab, x_end, text in ends:
            ax.annotate(text, (x_end, y_true), xytext=(x_end + 1, y_lab), textcoords="data",
                        va="center", fontsize=9, color="#3d3d3a", annotation_clip=False)
        ax.set_title(sub, loc="left", fontsize=10, color="#3d3d3a")
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 100)
        ax.set_xlim(0, 50)
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle(a.title, x=0.01, ha="left", fontsize=11, color="#1f1f1d")
    fig.tight_layout(rect=(0, 0, 0.98, 0.95), w_pad=9)
    fig.savefig(a.out, dpi=150)
    print(f"saved {a.out}")

    # second figure: solve rate in every round; exploit rounds solid, explore rounds dashed
    fig, ax = plt.subplots(figsize=(10, 5))
    ends = []
    for cond, label, color in CONDS:
        if cond not in data:
            continue
        rounds, solve, _ = data[cond]
        ex = [r for r in rounds if r % 2 == 1]
        xp = [r for r in rounds if r % 2 == 0]
        ax.plot(ex, [solve[r] for r in ex], color=color, lw=2, label=f"{label} (exploit)")
        ax.plot(xp, [solve[r] for r in xp], color=color, lw=1.2, ls=(0, (3, 2)), alpha=0.8,
                label=f"{label} (explore)")
        ends.append([solve[ex[-1]], solve[ex[-1]], ex[-1], f"{label} {solve[ex[-1]]:.0f}%"])
    ends.sort(key=lambda e: -e[0])
    for k in range(1, len(ends)):
        ends[k][1] = min(ends[k][1], ends[k - 1][1] - 5)
    for y_true, y_lab, x_end, text in ends:
        ax.annotate(text, (x_end, y_true), xytext=(x_end + 1, y_lab), textcoords="data",
                    va="center", fontsize=9, color="#3d3d3a", annotation_clip=False)
    ax.set_xlabel("Round")
    ax.set_ylabel("Solve rate (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 50)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8.5)
    ax.set_title("Solve rate per round (solid = exploit, odd rounds; dashed = explore, even rounds)",
                 loc="left", fontsize=10, color="#3d3d3a")
    fig.suptitle(a.title, x=0.01, ha="left", fontsize=11, color="#1f1f1d")
    fig.tight_layout(rect=(0, 0, 0.86, 0.96))
    out2 = Path(a.out).with_name(Path(a.out).stem + "_solve_rate.png")
    fig.savefig(out2, dpi=150)
    print(f"saved {out2}")


if __name__ == "__main__":
    main()
