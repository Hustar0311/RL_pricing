#!/usr/bin/env python
"""Fail fast (exit 1) when a scenario folder or driver-model file a job needs is missing on the platform (round 14: the T4 jobs of round 11 ran 2 h without their scenarios).
  python platform/check_scenarios.py S1t03 S1f24 S1r1 ...      each name: a setting of tools/signal_lib.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import signal_lib as L
bad = []
for s in sys.argv[1:]:
    st = L.SETTINGS[s]; f = Path(st["folder"])
    miss = [n for n in ("td", "tt", "vp", "dd_train", "dd_test", "permutation", "permutation2") if not (f / (n + ".npy")).exists()]
    if miss: bad.append("%s: %s missing %s" % (s, f, miss))
    if "preset_file" in st and not (L.ROOT / "configs" / st["preset_file"]).exists(): bad.append("%s: configs/%s missing" % (s, st["preset_file"]))
print("\n".join(bad) if bad else "scenarios ok: " + " ".join(sys.argv[1:]))
sys.exit(1 if bad else 0)
