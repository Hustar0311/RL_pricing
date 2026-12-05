import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_loading as dl


class DataLoadingTests(unittest.TestCase):
    def test_streamed_statistics_match_numpy(self):
        rng = np.random.RandomState(0)
        dd = rng.poisson(0.7, size=(1000, 12, 12)).astype(float)
        old = dl.STREAM_THRESHOLD_BYTES
        dl.STREAM_THRESHOLD_BYTES = 1  # force the streaming code path
        try:
            m, s = dl.mean_std_over_time(dd, chunk=137)
            w = rng.rand(12, 12)
            self.assertTrue(np.allclose(m, dd.mean(0), rtol=1e-12, atol=1e-14))
            self.assertTrue(np.allclose(s, dd.std(0), rtol=1e-10, atol=1e-14))
            self.assertTrue(np.allclose(dl.weighted_series(dd, w, chunk=137), np.sum(dd * w[None], axis=(1, 2)), rtol=1e-12))
            self.assertTrue(np.allclose(dl.total_series(dd, chunk=137), dd.sum(axis=(1, 2))))
        finally:
            dl.STREAM_THRESHOLD_BYTES = old

    def test_grid_arrays_are_bit_identical_to_original_expressions(self):
        grid = ROOT / "grid_small_dynamic" / "4" / "4"
        dd = dl.load_demand(str(grid / "dd_train.npy"))
        td = np.load(grid / "td.npy")
        self.assertNotIsInstance(dd, np.memmap)
        ref = np.load(grid / "dd_train.npy")
        m, s = dl.mean_std_over_time(dd)
        self.assertTrue(np.array_equal(m, ref.mean(0)) and np.array_equal(s, ref.std(0)))
        self.assertTrue(np.array_equal(dl.weighted_series(dd, td), np.sum(ref * td[None], axis=(1, 2))))
        self.assertTrue(np.array_equal(dl.total_series(dd), np.sum(ref, axis=(1, 2))))

    def test_large_array_stays_memory_mapped(self):
        with tempfile.TemporaryDirectory(dir=str(ROOT.parent / "tmp")) as d:
            path = Path(d) / "x.npy"
            np.save(path, np.zeros((100, 40, 40)))
            old = dl.STREAM_THRESHOLD_BYTES
            dl.STREAM_THRESHOLD_BYTES = 1000
            try:
                self.assertIsInstance(dl.load_demand(str(path)), np.memmap)
            finally:
                dl.STREAM_THRESHOLD_BYTES = old


if __name__ == "__main__":
    unittest.main()
