#!/usr/bin/env python
"""Environment check for the school platform (run on a GPU node inside a short job, and once on the login node).  Prints PASS/FAIL lines, exit code 1 on any FAIL."""
import importlib, os, platform, shutil, sys
bad = 0


def line(ok, msg):
    global bad
    bad += (not ok)
    print(("PASS " if ok else "FAIL ") + msg)


want = {"numpy": "1.24.3", "scipy": "1.10.1", "pandas": "2.0.3", "torch": "2.4.1"}
line(sys.version_info[:2] == (3, 8) or sys.version_info[:2] >= (3, 8), "python %s (needs >= 3.8)" % platform.python_version())
for m, v in want.items():
    try:
        mod = importlib.import_module(m); got = mod.__version__.split("+")[0]
        line(got == v, "%s %s (want %s)" % (m, mod.__version__, v))
    except Exception as e:   # noqa
        line(False, "%s import failed: %s" % (m, e))
try:
    import torch
    n = torch.cuda.device_count()
    line(n >= 1, "cuda devices visible: %d (login node: 0 is expected, a GPU job must see exactly the 1 card it asked for)" % n)
    if n:
        x = torch.randn(2048, 2048, device="cuda"); y = (x @ x).sum().item(); line(y == y, "cuda matmul ok on %s, %.1f GB" % (torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9))
        line(True, "CUDA_VISIBLE_DEVICES=%s" % os.environ.get("CUDA_VISIBLE_DEVICES"))
except Exception as e:   # noqa
    line(False, "torch cuda check failed: %s" % e)
root = os.environ.get("RLP_ROOT", os.getcwd())
for rel in ("RL_pricing_modified/main.py", "RL_pricing_modified/configs/t3_plan.json", "RL_pricing_baseline/nyc_small", "scenarios/nyc242_sb"):
    line(os.path.exists(os.path.join(root, rel)), "path %s under RLP_ROOT=%s" % (rel, root))
free = shutil.disk_usage(root).free / 1e9
line(free > 50, "free disk under RLP_ROOT: %.0f GB (a T8/T9 batch needs ~%d GB while running; see the estimate table)" % (free, 40))
sys.exit(1 if bad else 0)
