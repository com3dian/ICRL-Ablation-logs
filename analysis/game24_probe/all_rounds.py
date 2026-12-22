"""Estimate reward prediction errors for a uniform sample within each round."""
import argparse
import csv
import fcntl
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from .probe import game_rules, grading_prompt, out, pairs, read


def sample(count, seed):
    jobs = []
    for env, (_, run) in pairs.items():
        rules = game_rules(env, run)
        sources = [(run, range(51))]
        if env == 'swap':
            sources.append(('extend10-slurm-45034573_1/*45034573_1', range(51, 61)))
        for source, rounds in sources:
            pools = defaultdict(list)
            for row in read(env, source):
                if row[1] in rounds:
                    pools[row[1]].append(row)
            for r in rounds:
                pool = sorted(pools[r])
                if len(pool) != 100 or len({x[0] for x in pool}) != 100:
                    raise ValueError(f'Incomplete or duplicated {source} round {r}')
                rng = random.Random(f'{seed}/{env}/{r}')
                for i, _, q, a, solved, total in rng.sample(pool, count):
                    jobs.append(dict(env=env, source=source, round=r, id=i,
                                     phase='exploit' if r % 2 else 'explore',
                                     question=q, answer=a, solved=solved, total=total,
                                     prompt=grading_prompt(env, rules, q, a)))
    random.Random(seed).shuffle(jobs)
    return jobs


def rate(client, job):
    for _ in range(2):
        reply = client.generate(model='gpt-6-luna', prompt=job['prompt'],
                                temperature=0, max_tokens=1000, reasoning_effort='none')
        match = re.fullmatch(r'([01])\s+(\d{1,2})', reply.strip())
        if match and int(match[2]) <= 19:
            prediction = int(match[2])
            return dict(**job, reply=reply, predicted_reward=prediction,
                        error=abs(prediction - job['total']))
    raise ValueError(f"Invalid grade for {job['env']} round {job['round']} sample {job['id']}")


def summarize(folder, records):
    groups = defaultdict(list)
    for row in records:
        env, r = row['env'], row['round']
        window = '0-50' if r <= 50 else '51-60'
        for phase, index in [('all', 'all'), (row['phase'], 'all'), (row['phase'], r)]:
            groups[env, window, phase, index].append(row)
    path = folder / 'reward_error.csv'
    with path.with_suffix('.tmp').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['env','rounds','phase','round','n','mae','bias','exact_fraction'])
        for key, rows in sorted(groups.items(), key=lambda item: str(item[0])):
            writer.writerow([*key, len(rows), mean(x['error'] for x in rows),
                             mean(x['predicted_reward'] - x['total'] for x in rows),
                             mean(x['error'] == 0 for x in rows)])
    path.with_suffix('.tmp').replace(path)


def run(folder, jobs, client, workers):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'ratings.jsonl').open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.seek(0)
        def key(x):
            return x['env'], x['round'], x['id']
        pending = {key(j): j for j in jobs}
        records = []
        for line in f:
            if not line.endswith('\n'):
                raise ValueError('Incomplete final checkpoint line. Inspect ratings.jsonl before resuming.')
            row = json.loads(line)
            job = pending.pop(key(row), None)
            if job is None or any(row[k] != v for k,v in job.items()):
                raise ValueError('Checkpoint differs from sample. Use a new --output directory.')
            records.append(row)
        print(f'{len(records)} cached, {len(pending)} remaining in {folder}')
        try:
            with ThreadPoolExecutor(workers) as pool:
                for row in pool.map(lambda j: rate(client, j), pending.values()):
                    print(json.dumps(row), file=f, flush=True)
                    records.append(row)
                    if len(records) % 50 == 0:
                        summarize(folder, records)
                        print(f'{len(records)}/{len(jobs)} graded')
        finally:
            summarize(folder, records)
        print(f'Completed {len(records)} ratings. See {folder}/reward_error.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-round', type=int, default=10)
    parser.add_argument('--seed', type=int, default=222)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.per_round <= 100 or args.workers < 1:
        parser.error('Choose 1–100 samples per round and at least one worker.')
    jobs = sample(args.per_round, args.seed)
    folder = args.output or out / f'all_rounds_seed{args.seed}_n{args.per_round}'
    print(f'{len(jobs)} ratings including {10 * args.per_round} extension ratings. Output {folder}')
    if args.live and not args.dry_run:
        from ablation.client import SurfClient
        client = SurfClient(provider='cliproxy', env_file=Path('../ICRL-Ablation-/.env'))
        run(folder, jobs, client, args.workers)


if __name__ == '__main__':
    main()
