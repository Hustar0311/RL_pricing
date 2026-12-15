#!/usr/bin/env python
"""Print the numbers the timing jobs must send back (read-only).  python platform/timing_report.py [--queue gpu_old|common]
Scans $RLP_ROOT/RL_pricing_modified/results/**/train_log_*.csv of the timing runs (names containing 'timing_' or 'SMK'), the registry lines and the machine."""
import argparse, csv, glob, json, os, platform, subprocess, sys
root = os.environ.get("RLP_ROOT", os.path.expanduser("~/rlp"))
ap = argparse.ArgumentParser(); ap.add_argument("--queue", default="?"); a = ap.parse_args()


def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa
        return "n/a (%s)" % e


print("queue", a.queue, "| host", platform.node(), "| python", platform.python_version())
try:
    import torch
    print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| cuda available", torch.cuda.is_available(), "| devices", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0), "| %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))
except Exception as e:  # noqa
    print("torch import failed", e)
print("nvidia-smi:", sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"))
print("cpu:", sh("lscpu | grep 'Model name'"), "| cores", os.cpu_count(), "| mem", sh("free -g | sed -n 2p"))
print("%-70s %7s %12s %12s %12s %12s" % ("run (results folder)", "epochs", "mean_epoch_s", "max_epoch_s", "cuda_peak_MB", "rss_peak_MB"))
# os.walk, not glob: scenario folders are named like ".._scenarios_x", which glob's ** and * skip as hidden
logs = sorted(os.path.join(dp, f) for dp, _, fn in os.walk(os.path.join(root, "RL_pricing_modified", "results")) for f in fn if f.startswith("train_log_") and f.endswith(".csv"))
runs = {}
for f in logs:
    d = os.path.dirname(f)
    if "timing_" in d or "SMK" in d:
        runs.setdefault(d, []).append(f)
for d, fs in sorted(runs.items()):
    f = max(fs, key=lambda x: int(os.path.basename(x)[10:-4]))
    rows = list(csv.DictReader(open(f)))
    col = lambda k: [float(r[k]) for r in rows if r.get(k) not in (None, "")]
    ep = col("epoch_elapsed_seconds"); cu = col("cuda_peak_mb"); rs = col("peak_rss_mb")
    print("%-70s %7d %12.1f %12.1f %12s %12s" % (os.path.relpath(d, os.path.join(root, "RL_pricing_modified", "results")).split("/results/")[-1][-70:], len(rows), sum(ep) / max(len(ep), 1), max(ep or [0]), "%.0f" % max(cu) if cu else "-", "%.0f" % max(rs) if rs else "-"))
reg = os.path.join(root, "artifacts", "v2_runs", "t2", "registry.jsonl")
if os.path.exists(reg):
    for l in open(reg):
        r = json.loads(l)
        if r["name"].startswith("t10_") and "seed5" in r["name"] or "seed6" in r["name"]:
            print("registry", r["name"], "exit", r["exit_code"], "%.0f s" % r["seconds"])
