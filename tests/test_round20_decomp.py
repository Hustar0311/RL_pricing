"""Round 20: the two extra static policy classes of the price / share decomposition (tools/r20_decomp.py)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import r20_decomp as D  # noqa

TARGET = {"B": np.array([1.1, 1.3, 1.4, 1.2, 0.4]), "C": np.array([1.25, 0.2, 0.45, 0.5, 0.3])}


def score_of(mode, days):
    """Fake profit: a concave function of the expanded 4-period policy, maximal at TARGET[mode]."""
    tp, ts = D.expand(mode, TARGET[mode])

    def score(xs):
        out = []
        for x in xs:
            p, s = D.expand(mode, x)
            out.append(1000 - 100 * np.sum((p - tp) ** 2) - 100 * np.sum((s - ts) ** 2))
        return np.array(out)
    return score


class DecompTests(unittest.TestCase):
    def test_expand_and_project(self):
        p, s = D.expand("B", [1, 2, 3, 4, 0.3])
        self.assertEqual(p.tolist(), [1, 2, 3, 4]); self.assertEqual(s.tolist(), [0.3] * 4)
        p, s = D.expand("C", [1.5, 0.1, 0.2, 0.3, 0.4])
        self.assertEqual(p.tolist(), [1.5] * 4); self.assertEqual(s.tolist(), [0.1, 0.2, 0.3, 0.4])
        price4, share4 = [1.0, 1.2, 1.4, 1.2], [0.2, 0.3, 0.4, 0.3]
        np.testing.assert_allclose(D.project("B", price4, share4), [1.0, 1.2, 1.4, 1.2, 0.3])
        np.testing.assert_allclose(D.project("C", price4, share4), [1.2, 0.2, 0.3, 0.4, 0.3])

    def test_candidates_and_never_worse_than_constant_or_projection(self):
        const, b = (1.3, 0.3), ([1.1, 1.3, 1.4, 1.2], [0.25, 0.35, 0.45, 0.35])
        for mode in ("B", "C"):
            cands, sel = D.search_mode(score_of, mode, const, b, [(1,), (2,), (3,)], (1, 2, 3))
            self.assertEqual([c["kind"] for c in cands], ["search"] * 3 + ["constant", "b_projection", "b_projection_refined"])
            by = {c["kind"]: c["search_profit_pooled"] for c in cands}
            self.assertGreaterEqual(sel["search_profit_pooled"], by["constant"])
            self.assertGreaterEqual(sel["search_profit_pooled"], by["b_projection"])
            self.assertGreaterEqual(by["b_projection_refined"], by["b_projection"])
            x = sel["x"]; lo, hi, _, _ = D.bounds(mode)
            self.assertTrue(np.all(x >= lo - 1e-12) and np.all(x <= hi + 1e-12))
            np.testing.assert_allclose(x, TARGET[mode], atol=0.15)   # the search finds the optimum of the fake surface

    def test_shapley_adds_up(self):
        r = D.shapley({"A": [0, 1], "B": [2, 3], "C": [5, 7], "D": [10, 11]})
        self.assertAlmostEqual(r["V_price"][0] + r["V_share"][0], 10.0)
        self.assertAlmostEqual(r["interaction"][0], 2.5)        # mean of (3, 2)
        self.assertAlmostEqual(r["V_share_minus_V_price"][0], (5 + 6) / 2 - (2 + 2) / 2)

    def test_tiny_end_to_end(self):
        src_dir = ROOT.parent / "artifacts/v2_runs/r10/proto2"
        if not (src_dir / "S1_M2.json").exists() or not (ROOT.parent / "scenarios/supply_binding/vp.npy").exists():
            self.skipTest("benchmark cell or scenario not present")
        tmp = Path(tempfile.mkdtemp(dir=str(ROOT.parent / "tmp")))
        try:
            env = dict(os.environ, R10_PROTO_TINY="1", OMP_NUM_THREADS="1")
            run = subprocess.run([sys.executable, str(ROOT / "tools/r20_decomp.py"), "--cell", "S1_M2", "--setting", "S1", "--src", str(src_dir), "--out", str(tmp), "--workers", "8"],
                                 env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
            self.assertEqual(run.returncode, 0, run.stderr[-800:])
            res = json.loads((tmp / "S1_M2_decomp.json").read_text())
            self.assertEqual(set(res["modes"]), {"B", "C"})
            self.assertEqual(len(res["modes"]["B"]["candidates"]), 6)
            self.assertEqual(len(set(res["modes"]["B"]["share"])), 1)   # B: one share
            self.assertEqual(len(set(res["modes"]["C"]["price"])), 1)   # C: one price
            const = [c for c in res["modes"]["B"]["candidates"] if c["kind"] == "constant"][0]
            np.testing.assert_allclose(const["days"]["profit"], res["A"]["days"]["profit"], rtol=1e-6)   # the constant inside class B reproduces A
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
