"""Recompute the descriptive comparison offline with Python 3.10+."""
import csv
import json
from itertools import permutations
from pathlib import Path
from statistics import correlation, mean
import re

root = Path(__file__).parent
rates = json.loads((root/'rates.json').read_text())
obs = [json.loads(l) for l in (root/'ratings.jsonl').read_text().splitlines()]
assert len(obs) == len({(x['env'], x['question']) for x in obs}) == 80
for x in obs:
    match = re.fullmatch(r'([01])\s+(\d+)', x['reply'].strip())
    assert match, x['reply'][:100]
    solved, reward = map(int, match.groups())
    assert 0 <= reward <= 19
    x.update(predicted_solve=solved, predicted_reward=reward, error=abs(reward-x['total']))

def save(name, rows):
    with (root/name).open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]),extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

save('answers.csv', [{k:v for k,v in x.items() if k not in ('prompt','reply')} for x in obs])
results=[]
for env,(w,n) in rates.items():
    group=[x for x in obs if x['env']==env]
    assert len(group)==20 and sum(x['solved'] for x in group)==10
    results.append(dict(env=env, mae=mean(x['error'] for x in group),
        exact=sum(x['error']==0 for x in group),
        correct=sum(x['predicted_solve']==x['solved'] for x in group),
        true_positive=sum(x['predicted_solve'] for x in group if x['solved']),
        reward49=w[49], empty49=n[49], gap49=w[49]-n[49],
        last5=mean(w[i]-n[i] for i in range(41,50,2)), gap50=w[50]-n[50],
        gap0=w[0]-n[0]))
    print(results[-1])
save('summary.csv',results)
for metric in ('mae','correct','exact'):
    x=[r[metric] for r in results]
    for gap in ('gap49','last5','gap50'):
        y=[r[gap] for r in results]
        r=correlation(x,y)
        p=mean(abs(correlation(x,z))>=abs(r)-1e-10 for z in permutations(y))
        print(metric,gap,round(r,3),round(p,3))
    if metric=='mae':
        print('without hidden',correlation(x[:1]+x[2:],[r['gap49'] for r in results if r['env']!='hidden']))
        print('latest exploitation',correlation(x,[r['gap49'] for r in results[:3]]+[12]))
