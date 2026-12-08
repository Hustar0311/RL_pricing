import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import signal_lib as L
import t1_static as T


class Round5ToolsTest(unittest.TestCase):
    def test_t1_preset_config_equals_hand_set_sd_model(self):
        # the T1 static tool reads the sd_v2 preset file; it must equal the hand-built state-dependent configuration
        for s in ("S0", "S1", "S2", "S3"):
            kw, digest, status = T.preset_kw(s)
            self.assertEqual(kw, L.build_kw(s, "sd"), s)
            self.assertEqual(len(digest), 64)
            self.assertIn("draft", status)


if __name__ == "__main__":
    unittest.main()
