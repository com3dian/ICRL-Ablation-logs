"""From the repository root run python -m analysis.game24_plateau.run"""
import csv
from pathlib import Path
import numpy as np
from analysis.game24_probe.probe import pairs, read

OUT = Path(__file__).parent
N = 5000
NAMES = dict(normal='Normal', hidden='Hidden rule', explicit='Explicit base 7',
             swap='Base 7 with swapped operators')


def get_data(env):
    matrices = []
    for c, run in enumerate(pairs[env]):
        data = {(r, i): (q, y) for i,r,q,_,y,_ in read(env, run)}
        if env == 'swap':
            ext = f'extend10-slurm-45034573_{c}/*45034573_{c}'
            extra = {(r,i): (q,y) for i,r,q,_,y,_ in read(env, ext)}
            assert all(extra[k] == v for k,v in data.items())
            data = extra
        n = 61 if env == 'swap' else 51
        assert len(data) == n*100
        if not c:
            puzzles = [data[0,i][0] for i in range(100)]
        assert all(q == puzzles[i] for (r,i),(q,y) in data.items())
        matrices.append([[data[r,i][1] for i in range(100)] for r in range(n)])
    return np.array(matrices, dtype=float)


def fit(curves):
    """Row 0 is observed. Other rows are paired bootstrap replicates."""
    x = np.arange(curves.shape[1])
    knots = x[4:-5]
    designs = np.array([np.column_stack([np.ones(len(x)), x, np.maximum(x-k,0)])
                        for k in knots])
    coef = curves @ np.linalg.pinv(designs).transpose(0,2,1)
    loss = ((coef @ designs.transpose(0,2,1) - curves)**2).sum(axis=2)
    best = loss.argmin(axis=0)
    b = coef[best, np.arange(len(curves))]
    return knots[best], b[:,1]+b[:,2], b[0,1], designs[best[0]] @ b[0]


def save(name, rows):
    with (OUT/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze():
    rng = np.random.default_rng(222)
    slopes, gaps, plots = [], [], {}
    for env in pairs:
        data = get_data(env)
        # 100 puzzles, so counts of solves equal percentages.
        weights = np.vstack([np.ones(100),rng.multinomial(100,[.01]*100,size=N)])
        for end in ([60,50] if env=='swap' else [50]):
            for phase, start in [('exploit',1),('explore',0)]:
                rounds = np.arange(start,end+1,2)
                curves = weights @ data[:, rounds].transpose(0,2,1)
                breaks, flags, lines = [], [], []
                for condition, series in zip(['reward','empty'],curves):
                    k, slope, initial, line = fit(series)
                    lo, hi = np.quantile(slope[1:], [.05,.95])
                    flat = max(abs(lo),abs(hi),abs(slope[0])) < .5
                    flags.append(flat)
                    breaks.append(k)
                    lines.append(line)
                    slopes.append(dict(env=env,end=end,phase=phase,condition=condition,
                        knot=rounds[k[0]],initial=initial,slope=slope[0],lo90=lo,hi90=hi,
                        flat=flat,flat_025= max(abs(lo),abs(hi),abs(slope[0])) < .25,
                        flat_100=max(abs(lo),abs(hi),abs(slope[0])) < 1))
                if end == data.shape[1]-1:
                    plots[env, phase] = rounds, curves[:,0], lines, breaks, flags
                for window, first in [('post_break',np.maximum(*breaks)+1),
                                      ('last_five',np.full(N+1,len(rounds)-5))]:
                    mask = np.arange(len(rounds)) >= first[:,None]
                    avg = (curves*mask).sum(axis=2)/mask.sum(axis=1)
                    diff = avg[0]-avg[1]
                    low,high = np.quantile(diff[1:], [.025,.975])
                    gaps.append(dict(env=env,end=end,phase=phase,window=window,
                        both_flat=all(flags),first=rounds[first[0]],last=rounds[-1],
                        n=mask[0].sum(),reward=avg[0,0],empty=avg[1,0],
                        gap=diff[0],lo95=low,hi95=high))
    save('slopes.csv',slopes)
    save('gaps.csv',gaps)
    return plots


if __name__ == '__main__':
    plots = analyze()
    from .plot import draw
    draw(plots, NAMES, OUT)
