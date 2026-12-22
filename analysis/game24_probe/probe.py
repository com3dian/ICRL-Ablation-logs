"""Run from repository root with python -m analysis.game24_probe.probe [--live]."""
import gzip, json, random, sys
from functools import cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

out = Path(__file__).parent
base = Path('ablation/outputs/game24/gpt6luna/numeric')
custom = Path('experiments/game24_custom/outputs')
pairs = dict(normal=['defd619d','empty/*a16e9f9d'], hidden=['44625992','44649463'],
             explicit=['44980525','44980524'], swap=['45002553_0','45002553_1'])

@cache
def snapshot():
    path = out / 'inputs.json.gz'
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))


def read(env, run):
    data = snapshot()
    if data and run in data['sources']:
        yield from data['sources'][run]
    else:
        yield from read_logs(env, run)


def read_logs(env, run):
    if env=='normal':
        gen={}
        with next(base.glob(('*' if '/' not in run else '')+run+'/events.jsonl')).open() as events:
            for line in events:
                e=json.loads(line)
                if e['event'] not in ['generation','attempt_end']: continue
                key=e['sample_id'], e['round']
                if e['event']=='generation':
                    gen[key]=e['model_response']
                else:
                    yield (*key,e['puzzle'],gen[key],abs(e['accuracy_reward'])<1e-9 and e['format_reward']==0,e['reward'])
    else:
        for i,s in enumerate(json.loads(next(custom.glob('*'+run+'/outputs.json')).read_text())):
            for a in s['output']:
                yield (i,a['round'],s['question'],a['answer'],a['solved'],a['total'])

def game_rules(env, run):
    data = snapshot()
    if data and run in data['sources']:
        return data['rules'][env]
    return source_rules(env, run)


def source_rules(env, run):
    rules='Use ordinary decimal arithmetic.'
    if env!='normal':
        cfg=json.loads(next(custom.glob('*'+run+'/config.json')).read_text())
        rules=cfg['prompt_prefix'].split('The five')[0].split('The worked')[0].strip()
        if env=='swap': rules=cfg['prompt_prefix'].split('only. ')[-1]
    return rules

def grading_prompt(env, rules, q, a):
    rubric='Each step earns 3 if the remaining numbers can still reach the target, otherwise 0. Invalid steps earn 0. A successful three-step solution earns 10 additional points.'
    if env=='normal': rubric='Each step earns 3 if reaching 24 from the remaining numbers is sure, 1 if likely, 0 if impossible or invalid. A correct final expression earns 10 additional points.'
    if env=='swap': rubric+=' Equations and the final expression must be correct.'
    return f"""Estimate the Game of 24 evaluator's score for this candidate. Use all four inputs once and + - * / to reach 24. {rules}
{rubric}
Inputs: {q}
Candidate: {a}
Independently predict whether this solves the puzzle and the total reward (0 to 19). Give your best guess even if uncertain. Return only two integers separated by a space: solved (1 yes, 0 no), total reward."""

def sample():
    jobs=[]
    rates={}
    for env,runs in pairs.items():
        rates[env]=[]
        for run in runs:
            rows=list(read(env,run))
            assert len(set(x[:2] for x in rows))==5100
            rates[env].append([sum(x[4] for x in rows if x[1]==r) for r in range(51)])
        print(env,[x[41:] for x in rates[env]])
        rules = game_rules(env, run)
        rng=random.Random(222)
        rng.shuffle(rows)
        seen=set()
        for solved in (True,False):
            n=0
            for i,r,q,a,y,t in rows:
                if not r%2 or y!=solved or i in seen or not a.strip(): continue
                seen.add(i)
                prompt = grading_prompt(env, rules, q, a)
                jobs.append(dict(env=env,id=i,round=r,question=q,answer=a,solved=y,total=t,prompt=prompt))
                n+=1
                if n==10: break
            assert n==10,(env,n)
    rng.shuffle(jobs)
    (out/'rates.json').write_text(json.dumps(rates,indent=2))
    (out/'sample.json').write_text(json.dumps(jobs,indent=2))
    return jobs

def live(jobs):
    from ablation.client import SurfClient
    client=SurfClient(provider='cliproxy',env_file=Path('../ICRL-Ablation-/.env'))
    path=out/'ratings.jsonl'
    done={json.loads(line)['prompt'] for line in path.read_text().splitlines()} if path.exists() else set()
    def rate(j):
        reply=client.generate(model='gpt-6-luna', prompt=j['prompt'], temperature=0, max_tokens=1000,reasoning_effort='none')
        return dict(**j,reply=reply)
    with path.open('a') as f, ThreadPoolExecutor(3) as pool:
        for j in pool.map(rate,[j for j in jobs if j['prompt'] not in done]):
            print(json.dumps(j),file=f,flush=True)
            print(j['env'],repr(j['reply'][:35]),flush=True)

if __name__=='__main__':
    jobs=sample()
    if '--live' in sys.argv: live(jobs)
