"""Run after the plateau analysis and the 20-answer reward error probe."""
import csv
from itertools import permutations
from pathlib import Path
from statistics import correlation, linear_regression, mean

root = Path(__file__).parent
with (root/'gaps.csv').open() as f:
    gaps = [r for r in csv.DictReader(f) if r['phase']=='exploit' and r['window']=='post_break']
with (root.parent/'game24_probe/all_rounds_seed222_n20/reward_error.csv').open() as f:
    errors = {(r['env'],int(r['round'])):float(r['mae']) for r in csv.DictReader(f)
              if r['round']!='all' and int(r['n'])==20}

def compare(mode):
    rows = []
    for row in gaps:
        if row['env']=='swap' and int(row['end']) != (50 if mode=='common' else 60):
            continue
        first, last = int(row['first']),int(row['last'])
        rounds = range(first,last+1,2)
        if mode=='all_exploit':
            rounds = range(1,last+1,2)
        if mode=='all_rounds':
            rounds = range(last+2)
        x = mean(errors[row['env'],i] for i in rounds)
        rows.append(dict(env=row['env'],first=first,last=last,n_ratings=len(rounds)*20,
                         mae=x,gap=float(row['gap']),lo=float(row['lo95']),hi=float(row['hi95'])))
    return rows

def report(label, rows):
    x = [r['mae'] for r in rows]
    y = [r['gap'] for r in rows]
    slope, intercept = linear_regression(x,y)
    r = correlation(x,y)
    p = mean(abs(correlation(x,z))>=abs(r)-1e-10 for z in permutations(y))
    print(label,dict(slope=slope,intercept=intercept,r=r,R2=r*r,p=p,
                     rank=correlation([sorted(x).index(i) for i in x],[sorted(y).index(i) for i in y])))
    return slope, intercept

if __name__=='__main__':
    rows=compare('matched')
    print(rows)
    slope, intercept=report('matched',rows)
    for row in rows:
        report('without '+row['env'],[v for v in rows if v!=row])
    for mode in ('common','all_exploit','all_rounds'):
        report(mode,compare(mode))
    with (root/'relationship.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.9))
    fig.subplots_adjust(left=.12,right=.96,top=.81,bottom=.22)
    ink='#183345'
    fig.text(.12,.925,'Reward prediction error and solve-rate gain',weight='bold',size=16,color=ink)
    fig.text(.12,.865,'Matched exploitation rounds after both breakpoints   •   Four games',color='#476476')
    ax.axhline(0,color='#9daeb4',lw=1)
    ax.plot([0,16],[intercept,intercept+16*slope],ls='--',color='#687989',lw=1.5)
    labels=['Normal','Hidden rule','Explicit base 7','Swapped operators']
    for row,name,(dx,dy) in zip(rows,labels,[(10,-4),(-11,0),(10,6),(10,-16)]):
        x,y=row['mae'],row['gap']
        c='#a8441a' if name=='Hidden rule' else '#006d78'
        ax.errorbar(x,y,yerr=[[y-row['lo']],[row['hi']-y]],fmt='o',ms=8,capsize=4,color=c,ecolor=c,lw=1.4)
        ax.annotate(name,(x,y),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',
                    va='center',color=c,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=1))
    ax.set(xlim=(0,16),ylim=(-4,29),xlabel='Mean absolute reward error (0–19)',ylabel='Solve-rate gain (percentage points)')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e4eaed')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=ink)
    fig.text(.12,.04,'Dashed line shows the linear fit. Bars show 95% bootstrap intervals for the solve-rate gaps.',size=9,color='#476476')
    fig.savefig(root/'relationship.png',dpi=150)
