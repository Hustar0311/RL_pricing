#!/usr/bin/env python
"""Run a manifest of training jobs one after another inside ONE platform job (one GPU per job), so that a job slot is not wasted per run.
  python platform/job_packer.py --manifest platform/manifests/t8.txt [--start 0 --end 20] [--state <dir>] [--device cuda]
manifest lines (blank and # lines ignored):
  t3  <setting> <market> <policy> <seed>        -> tools/t2_run.py --t3 ... --auto_resume   (then tools/post_run.py: test-day evaluation + policy_best.pt export)
  plan <plan.json> <job name>                   -> tools/batch_run.py <plan.json> --job <name>   (resumes from its newest checkpoint; no post step)
State dir (default <ROOT>/artifacts/v2_runs/packer/<manifest name>_<start>_<end>): done.txt, failed.txt, packer.log.  A line in done.txt is skipped on re-submission;
an interrupted run resumes from its newest checkpoint (--auto_resume / batch_run); a failed run is written to failed.txt (with the reason) and the packer goes on.
A t3 line is written to done.txt only if t2_run and post_run exit 0 AND verify_t3.check_line() finds every piece of evidence (status OK); otherwise it goes to failed.txt.
Exit code 0 if every line is done, 2 if some failed, 3 after SIGTERM (job killed at the wall-clock limit): the running child is terminated, the current line is logged
INTERRUPTED (neither done nor failed) and resumes from its newest checkpoint when the slice is re-submitted."""
import argparse, os, signal, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STOP = False
CHILD = None
sys.path.insert(0, str(HERE))
import verify_t3  # noqa: E402


def _term(*_):
    global STOP
    STOP = True
    if CHILD is not None and CHILD.poll() is None:
        try:
            os.killpg(CHILD.pid, signal.SIGTERM)   # the child runs in its own process group (t2_run + main.py)
        except ProcessLookupError:
            pass


def run_step(cmd, env):
    global CHILD
    CHILD = subprocess.Popen(cmd, cwd=str(ROOT), env=env, start_new_session=True)
    if STOP:   # signal arrived between two steps
        _term()
    rc = CHILD.wait()
    CHILD = None
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--state", default=None); ap.add_argument("--device", default="cuda"); ap.add_argument("--w", default="0.25")
    a = ap.parse_args()
    lines = [l.split() for l in Path(a.manifest).read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")][a.start:a.end]
    state = Path(a.state) if a.state else ROOT.parent / "artifacts" / "v2_runs" / "packer" / "{}_{}_{}".format(Path(a.manifest).stem, a.start, min(a.end, a.start + len(lines)))
    state.mkdir(parents=True, exist_ok=True)
    done_f, fail_f, log_f = state / "done.txt", state / "failed.txt", state / "packer.log"
    done = set(done_f.read_text().splitlines()) if done_f.exists() else set()
    signal.signal(signal.SIGTERM, _term)
    env = dict(os.environ, T2_DEVICE=a.device, TMPDIR=os.environ.get("TMPDIR", str(ROOT.parent / "tmp")), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    py = sys.executable
    n_fail = n_int = 0
    stopped = False
    for ln in lines:
        key = " ".join(ln)
        if key in done:
            continue
        if STOP:
            stopped = True
            break
        if ln[0] == "t3":
            _, st, mk, pol, seed = ln
            cmds = [[py, str(ROOT / "tools" / "t2_run.py"), "--setting", st, "--policy", pol, "--seed", seed, "--t3", "--market", mk, "--auto_resume"],
                    [py, str(ROOT / "tools" / "post_run.py"), "--setting", st, "--market", mk, "--policy", pol, "--seed", seed, "--t3", "--w", a.w]]
        elif ln[0] == "plan":
            cmds = [[py, str(ROOT / "tools" / "batch_run.py"), ln[1], "--job", ln[2], "--registry", str(ROOT.parent / "artifacts" / "v2_runs" / "registry.jsonl")]]
        else:
            raise SystemExit("unknown manifest kind: " + ln[0])
        t0 = time.time(); rc = 0; why = ""
        for c in cmds:
            rc = run_step(c, env)
            if rc != 0:
                why = "{} exit {}".format(Path(c[1]).stem, rc)
                break
        if rc == 0 and ln[0] == "t3":   # evidence check, not just exit codes
            v = verify_t3.check_line(ROOT, ln)
            if v["status"] != "OK":
                rc, why = 1, "verify {}: {}".format(v["status"], "; ".join(v["problems"] + v["notes"]))
        interrupted = STOP and rc != 0
        with open(log_f, "a") as f:
            f.write("%s\t%s\t%s\t%.0f s%s\n" % (time.strftime("%F %T"), key, "INTERRUPTED" if interrupted else "rc=%d" % rc, time.time() - t0, "\t" + why if why else ""))
        if interrupted:
            n_int += 1
            break
        if rc == 0:
            with open(done_f, "a") as f:
                f.write(key + "\n")
        else:
            n_fail += 1
            with open(fail_f, "a") as f:
                f.write("%s\trc=%d\t%s\n" % (key, rc, why))
    if n_int or stopped:
        sys.exit(3)   # SIGTERM: unfinished lines remain; re-submit the slice
    sys.exit(2 if n_fail else 0)


if __name__ == "__main__":
    main()
