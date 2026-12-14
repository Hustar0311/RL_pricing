#!/usr/bin/env python
"""Environment check for the school platform (round 10).  Run on ln03 once (no GPU expected there) and at the start of every GPU job.  PASS/FAIL/WARN lines; exit 1 on any FAIL.
WARN = data not uploaded yet (not an error); FAIL = wrong package version, missing code/config, no CUDA inside a GPU job."""
import importlib, os, platform, shutil, subprocess, sys
bad = 0


def line(ok, msg, warn=False):
    global bad
    bad += (not ok) and not warn
    print(("PASS " if ok else ("WARN " if warn else "FAIL ")) + msg)


root = os.environ.get("RLP_ROOT", os.path.expanduser("~/rlp"))
in_gpu_job = os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "NoDevFiles")
line(sys.version_info[:2] == (3, 8), "python %s (the environment is 3.8.20)" % platform.python_version())
for m, v in {"numpy": "1.24.3", "scipy": "1.10.1", "pandas": "2.0.3", "torch": "2.4.1", "matplotlib": "3.7.2", "tensorboard": "2.14.0"}.items():
    try:
        mod = importlib.import_module(m); got = mod.__version__.split("+")[0]
        line(got == v, "%s %s (want %s)" % (m, mod.__version__, v))
    except Exception as e:   # noqa
        line(False, "%s import failed: %s" % (m, e))
try:
    import torch
    n = torch.cuda.device_count()
    line(torch.version.cuda == "11.8", "torch CUDA build %s (want 11.8)" % torch.version.cuda)
    line(n >= 1 if in_gpu_job else True, "cuda devices visible: %d (login node / CPU job: 0 is expected, a GPU job must see exactly 1)" % n)
    if n:
        x = torch.randn(2048, 2048, device="cuda"); y = (x @ x).sum().item(); line(y == y, "cuda matmul ok on %s, %.1f GB, capability %s" % (torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9, torch.cuda.get_device_capability(0)))
        line(True, "CUDA_VISIBLE_DEVICES=%s" % os.environ.get("CUDA_VISIBLE_DEVICES"))
except Exception as e:   # noqa
    line(False, "torch cuda check failed: %s" % e)
code = os.path.join(root, "RL_pricing_modified")
for rel in ("main.py", "configs/driver_model_v2e_w025_bdB.json", "configs/driver_model_m0_v0rules.json", "tools/t2_run.py", "platform/job_packer.py"):
    line(os.path.exists(os.path.join(code, rel)), "code %s" % rel)
try:
    h = subprocess.run([sys.executable, os.path.join(code, "main.py"), "--help"], capture_output=True, text=True, timeout=120).stdout
    line("--driver_decision_timing" in h and "--driver_dropoff_decision_prob" in h, "main.py has --driver_decision_timing / --driver_dropoff_decision_prob (pull the latest origin/v2/decoupled-share-scalable)")
except Exception as e:   # noqa
    line(False, "main.py --help failed: %s" % e)
for rel in ("artifacts/nyc_driver_params/driver_params_nyc.json", "artifacts/v2_runs/r10/static_B/S1_M2_start_b.json", "scenarios/supply_binding/dd_train.npy", "scenarios/nyc_agg30/dd_train.npy",
            "scenarios/nyc30_sb/dd_train.npy", "RL_pricing_baseline/nyc_small/dd_train.npy", "scenarios/nyc242_sb/dd_train.npy", "scenarios/nyc242_sb/groups_k4.npy"):
    line(os.path.exists(os.path.join(root, rel)), "data %s" % rel, warn=True)
free = shutil.disk_usage(root if os.path.exists(root) else os.path.expanduser("~")).free / 1e9
line(True, "df free %.0f GB (shared file system; your own use and charge: portal; 2 TB free quota)" % free)
print("TMPDIR=%s TEMP=%s TMP=%s PYTHONNOUSERSITE=%s T2_R10=%s" % tuple(os.environ.get(k) for k in ("TMPDIR", "TEMP", "TMP", "PYTHONNOUSERSITE", "T2_R10")))
sys.exit(1 if bad else 0)
