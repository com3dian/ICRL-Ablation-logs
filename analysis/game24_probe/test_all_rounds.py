import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

from .all_rounds import run, sample


class TestProbe(unittest.TestCase):
    def test_sample_and_resume(self):
        jobs = sample(10, 222)
        counts = Counter((j['env'], j['round']) for j in jobs)
        self.assertEqual(len(counts), 214)
        self.assertEqual(set(counts.values()), {10})
        self.assertEqual(len({(j['env'],j['round'],j['id']) for j in jobs}), 2140)
        client = Mock()
        client.generate.return_value = '0 3'
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            run(folder, jobs[:3], client, 2)
            run(folder, jobs, client, 2)
            self.assertEqual(client.generate.call_count, len(jobs))
            with (folder/'reward_error.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 214 + 5*3)
            for row in rows:
                if row['phase'] == 'all':
                    selected = [j for j in jobs if j['env'] == row['env']
                                and (j['round'] <= 50) == (row['rounds'] == '0-50')]
                    self.assertEqual(len(selected), int(row['n']))
                    self.assertAlmostEqual(float(row['mae']),
                        sum(abs(j['total'] - 3) for j in selected)/len(selected))
