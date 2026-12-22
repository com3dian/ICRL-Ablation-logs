"""Verify the archived reward probe offline with the Python standard library."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from .all_rounds import sample, summarize
from .probe import out


def check():
    folder = out / 'all_rounds_seed222_n20'
    jobs = sample(20, 222)
    records = [json.loads(line) for line in (folder/'ratings.jsonl').read_text().splitlines()]
    assert len(jobs) == len(records) == 4280
    for job, row in zip(jobs, records):
        assert all(row[k] == v for k,v in job.items()), (job['env'], job['round'], job['id'])
        solved, prediction = map(int, row['reply'].split())
        assert solved in (0,1) and 0 <= prediction <= 19
        assert prediction == row['predicted_reward']
        assert row['error'] == abs(prediction - row['total'])
    with TemporaryDirectory() as tmp:
        summarize(Path(tmp), records)
        assert (Path(tmp)/'reward_error.csv').read_text() == (folder/'reward_error.csv').read_text()
    print('Verified 4,280 ratings, prompts, sampled inputs, errors and summary rows.')


if __name__ == '__main__':
    check()
