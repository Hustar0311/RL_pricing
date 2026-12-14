#!/usr/bin/env python
"""Round 7 T2 queue runner (w = 0.25).  python tools/queue_run.py --list queue.txt --workers 3 [--w 0.25]
queue.txt lines: "<setting> <policy> <seed>".  Each job is started with tools/t2_run.py as its own process; its PID goes to
artifacts/v2_runs/pids/<jobname>.pid.  The runner itself writes pids/queue_runner.pid.  New jobs are not started while free disk space is < 8 GB.
A job that exits non-zero is listed in pids/queue_failed.txt (nothing is deleted for it).  Stop: kill $(cat pids/<jobname>.pid) for one job;
to cancel the rest of the queue, delete the lines from the list file's `.todo` copy (the runner re-reads it before every start)."""
import argparse, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PIDS = ROOT.parent / "artifacts" / "v2_runs" / "pids"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--w", default="0.25")
    a = ap.parse_args()
    PIDS.mkdir(parents=True, exist_ok=True)
    (PIDS / "queue_runner.pid").write_text(str(os.getpid()))
    todo = Path(a.list + ".todo"); shutil.copy(a.list, todo)
    env = dict(os.environ, T2_OMP=os.environ.get("T2_OMP", "5"), TMPDIR=str(ROOT.parent / "tmp"))
    running = {}
    while True:
        for name, (proc, _) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                del running[name]
                if rc == 0:   # default post step (2026-12-10): CRN test-day evaluation + policy_best.pt export, own PID file
                    parts = name.split("_")
                    if parts[0] in ("t3", "t10"):
                        post = ["--setting", parts[1], "--market", parts[2], "--policy", parts[3], "--seed", parts[4][4:], "--t3"]
                    else:
                        post = ["--setting", parts[1], "--policy", parts[2], "--seed", parts[3][4:]]
                    plog = open(PIDS / ("post_" + name + ".out"), "w")
                    pp = subprocess.Popen([sys.executable, str(ROOT / "tools" / "post_run.py")] + post + ["--w", a.w],
                                          cwd=str(ROOT), stdout=plog, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                    (PIDS / ("post_" + name + ".pid")).write_text(str(pp.pid))
                if rc != 0:
                    with open(PIDS / "queue_failed.txt", "a") as f:
                        f.write("{} exit {}\n".format(name, rc))
        lines = [l.split() for l in todo.read_text().splitlines() if l.strip()]
        if not lines and not running:
            return
        free_gb = shutil.disk_usage(str(ROOT.parent)).free / 1e9
        if lines and len(running) < a.workers and free_gb >= 8:
            first = lines[0]
            todo.write_text("".join(" ".join(l) + "\n" for l in lines[1:]))
            t3 = len(first) == 4   # round 8: "<setting> <market> <policy> <seed>" = T3 run
            if t3:
                st, mk, pol, seed = first
                name = "{}_{}_{}_{}_seed{}".format("t10" if os.environ.get("T2_R10") else "t3", st, mk, pol, seed)
                extra = ["--market", mk, "--t3"]
            else:
                st, pol, seed = first
                name = "t2w25_{}_{}_seed{}".format(st, pol, seed)
                extra = []
            log = open(PIDS / (name + ".out"), "w")
            proc = subprocess.Popen([sys.executable, str(ROOT / "tools" / "t2_run.py"), "--setting", st, "--policy", pol, "--start", "warm", "--seed", seed, "--w", a.w] + extra,
                                    cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env)
            (PIDS / (name + ".pid")).write_text(str(proc.pid))
            running[name] = (proc, log)
            time.sleep(20)
            continue
        time.sleep(30)


if __name__ == "__main__":
    main()
