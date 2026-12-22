"""Export the small subset of source fields used by the Game24 analyses."""
import gzip
import json
from .probe import out, pairs, read_logs, source_rules


def export():
    sources = {}
    rules = {}
    for env, runs in pairs.items():
        rules[env] = source_rules(env, runs[1])
        for condition, run in enumerate(runs):
            keys = [run]
            if env == 'swap':
                keys.append(f'extend10-slurm-45034573_{condition}/*45034573_{condition}')
            for key in keys:
                rows = [[i, r, q, answer if condition else None, solved, total]
                        for i,r,q,answer,solved,total in read_logs(env, key)]
                expected = 6100 if key.startswith('extend') else 5100
                assert len(rows) == len({(x[0],x[1]) for x in rows}) == expected
                sources[key] = rows
    data = json.dumps(dict(rules=rules, sources=sources), separators=(',',':')).encode()
    (out/'inputs.json.gz').write_bytes(gzip.compress(data, mtime=0))


if __name__ == '__main__':
    export()
