"""Round 35: the resumable evaluation loop and the condition table."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import r35  # noqa: E402


class Pool:
    def __init__(self):
        self.seen = []

    def map(self, fn, jobs, chunksize=1):
        self.seen += [(j["name"], j["seed"]) for j in jobs]
        return [dict(profit=float(j["seed"])) for j in jobs]


class Round35Test(unittest.TestCase):
    def test_evaluate_skips_saved_days_and_counts_the_rest(self):
        jobs = [dict(name="a", seed=s) for s in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eval.json"
            path.write_text(json.dumps(dict(a={"0": dict(profit=0.0)})))
            pool = Pool()
            self.assertEqual(r35.evaluate(pool, path, jobs, 2, time.time() - 1), 4)      # past the deadline: nothing runs
            self.assertEqual(r35.evaluate(pool, path, jobs, 2, time.time() + 60), 0)
            self.assertEqual(pool.seen, [("a", s) for s in (1, 2, 3, 4)])
            self.assertEqual(sorted(json.loads(path.read_text())["a"]), ["0", "1", "2", "3", "4"])

    def test_conditions(self):
        self.assertEqual(r35.CONDS["w10"][1], 10)
        self.assertEqual([n for n, c in r35.CONDS.items() if c[2] == 1], ["g144_1"])
        self.assertEqual({c[3] for n, c in r35.CONDS.items() if n.startswith(("g64", "g144"))}, {8})
        for seeds in (r35.COND_EVAL, r35.TD3_EVAL):
            self.assertEqual(len(set(seeds)), 100)


if __name__ == "__main__":
    unittest.main()
