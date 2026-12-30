"""Verify FTQ timings and serialized output identity from the two recorded runs."""
import csv
import gzip
from itertools import product
from pathlib import Path
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parent
SIZES = (16,32,48,64,96,128,192,256,384,512)
PROJECTIONS = "q k v o gate up down".split()


class NativeTrials(unittest.TestCase):
    def replay(self, path):
        samples = {}
        hashes = {}
        with gzip.open(path / 'samples.csv.gz', 'rt') as f:
            for row in csv.DictReader(f):
                layer, proj, _ = row['matrix'].split('_')
                key = (int(layer[1:]),row['cache'],proj,int(row['bits']),int(row['M']))
                arm = row['arm']
                self.assertIn(arm, ('base','opt'))
                self.assertTrue(0 <= float(row['rel']) < .001)
                for name in ('source_sha','blob_sha','output_sha'):
                    self.assertRegex(row[name], r'^[0-9a-f]{64}$')
                sig = tuple(row[name] for name in ('calls','copies','source_sha','blob_sha','output_sha'))
                self.assertEqual(hashes.setdefault(key,sig),sig)
                copies = int(row['copies'])
                self.assertEqual(copies>1, key[1]=='ring')
                self.assertGreaterEqual(int(row['calls']),copies)
                self.assertEqual(int(row['calls']) % copies,0)
                trial = (arm,int(row['round']))
                cell = samples.setdefault(key,{})
                self.assertNotIn(trial,cell)
                if key[0]==35:
                    self.assertEqual(row['us'],'')
                    cell[trial]=None
                else:
                    self.assertGreater(float(row['us']),0)
                    cell[trial]=float(row['us'])
        checks = { (35,'edges',p,b,m) for p,b,m in product(PROJECTIONS,(3,4),
                   [1]+[s+d for s in SIZES for d in (-1,1)]) }
        self.assertEqual(len(checks),294)
        for k in checks:
            self.assertEqual(set(samples.pop(k)), {('base',0),('opt',0)})
        self.assertEqual(len(samples),416)
        with (path / 'cells.csv').open() as f:
            for r in csv.DictReader(f):
                k = (int(r['layer']),r['cache'],r['projection'],int(r['bits']),int(r['M']))
                rounds = 12 if k[0]==11 else 25 if k[-1]==1 else 15
                cell = samples.pop(k)
                self.assertEqual(len(cell),rounds*2)
                for arm in ('base','opt'):
                    value = median(cell[arm,i] for i in range(rounds))
                    self.assertEqual(f'{value:.6f}',r[arm+'_us'])
        self.assertFalse(samples)
        return hashes

    def test_runs(self):
        self.assertEqual(self.replay(ROOT / 'first'),self.replay(ROOT / 'repeat'))
        self.assertEqual((ROOT/'first/native.sha').read_bytes(),(ROOT/'repeat/native.sha').read_bytes())


if __name__ == '__main__':
    unittest.main()
