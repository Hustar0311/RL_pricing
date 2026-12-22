"""Round 21: the seeded re-search of the (b) solution (tools/r21_rsb.py)."""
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
import r21_rsb as S  # noqa


class ResearchTests(unittest.TestCase):
    def test_starts_are_candidates_and_search_order(self):
        x = lambda v: np.full(8, v)
        starts = [x(1.0), x(2.0), x(3.0), x(4.0)]       # profit = -(mean - 3)^2: B is best
        pooled = lambda xs: np.array([-(np.mean(v) - 3.0) ** 2 for v in xs])
        calls = []

        def search(x0, j):
            calls.append((float(x0[0]), j)); return x0 + 10.0, 0.0   # every search gets worse
        se, st, sel = S.research(search, pooled, starts)
        self.assertEqual(calls, [(1.0, 0), (2.0, 1), (3.0, 2), (4.0, 3), (3.0, 4)])
        self.assertEqual([c["kind"] for c in st], list(S.STARTS))
        self.assertEqual(sel["kind"], "B")                # a start solution is kept when no search beats it
        self.assertEqual(len(se), 5)
        _, _, sel = S.research(lambda x0, j: (x0.copy(), 0.0), pooled, starts)
        self.assertEqual(sel["kind"], "search")           # ties go to a search result

    def test_start_vectors(self):
        d = dict(price=[1, 2, 3, 4], share=[0.1, 0.2, 0.3, 0.4])
        v = S.start_vectors((1.5, 0.3), d, d, d)
        np.testing.assert_allclose(v[0], [1.5] * 4 + [0.3] * 4); np.testing.assert_allclose(v[3], [1, 2, 3, 4, 0.1, 0.2, 0.3, 0.4])

    def test_tiny_end_to_end(self):
        src = ROOT.parent / "artifacts/v2_runs/r10/proto2"; dec = ROOT.parent / "artifacts/v2_runs/r20/decomp/S1_M2_decomp.json"
        if not (src / "S1_M2.json").exists() or not dec.exists() or not (ROOT.parent / "scenarios/supply_binding/vp.npy").exists():
            self.skipTest("benchmark cell, decomposition or scenario not present")
        tmp = Path(tempfile.mkdtemp(dir=str(ROOT.parent / "tmp")))
        try:
            env = dict(os.environ, R10_PROTO_TINY="1", OMP_NUM_THREADS="1")
            run = subprocess.run([sys.executable, str(ROOT / "tools/r21_rsb.py"), "--cell", "S1_M2", "--setting", "S1", "--src", str(src), "--decomp", str(dec), "--out", str(tmp), "--workers", "8"],
                                 env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
            self.assertEqual(run.returncode, 0, run.stderr[-800:])
            res = json.loads((tmp / "S1_M2_rs.json").read_text()); old = json.loads((src / "S1_M2.json").read_text())
            self.assertEqual(len(res["b_search"]), 5); self.assertEqual([c["kind"] for c in res["b_starts"]], list(S.STARTS))
            self.assertTrue(res["check"]["ok"]); self.assertEqual(res["b_prev"], old["b"])
            np.testing.assert_allclose(res["b_starts"][1]["days"]["profit"], old["b"]["days"]["profit"][:2], rtol=1e-6)
            np.testing.assert_allclose(res["b_starts"][0]["days"]["profit"], old["const"]["days"]["profit"][:2], rtol=1e-6)   # the constant as a 4-period policy
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
