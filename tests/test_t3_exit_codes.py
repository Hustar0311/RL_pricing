"""Exit-code / evidence chain of the T3 batch (t2_run -> post_run -> verify_t3 -> job_packer), on a simulated workspace with a FAKE main.py.
No real training: the fake main.py is steered by environment variables
  FAKE_RC (exit code after writing its files), FAKE_EPOCHS (number of epoch logs written), FAKE_NOCRN (crn_test writes no file), FAKE_CRN_RC,
  FAKE_SIGNAL (the process kills itself with this signal), FAKE_SLEEP (seconds to sleep after writing a marker)."""
import json, os, signal, subprocess, sys, time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FAKE_MAIN = r'''
import json, os, signal, sys, time
a = sys.argv[1:]
def val(k, d=None):
    return a[a.index(k) + 1] if k in a else d
name = "{}_{}_{}".format(val("-n"), val("--passenger_model"), val("--seed"))
paths = dict(models="results/D/models/" + name, results="results/D/results/" + name)
if "--dry_run" in a:
    print(json.dumps(dict(paths=paths))); sys.exit(0)
mode, here = val("-m"), os.path.dirname(os.path.abspath(__file__))
models, results, tests = [os.path.join(here, paths["models"]), os.path.join(here, paths["results"]), os.path.join(here, paths["results"].replace("/results/", "/tests/", 1))]
if mode == "train":
    import torch
    os.makedirs(models, exist_ok=True); os.makedirs(results, exist_ok=True)
    n = int(os.environ.get("FAKE_EPOCHS", "100"))
    for k in range(1, n + 1):
        if k == n or k % 10 == 0:
            with open(os.path.join(results, "train_log_%d.csv" % k), "w") as f:
                f.write("epoch,profit\n" + "".join("%d,1.0\n" % i for i in range(1, k + 1)))
    json.dump(dict(best_epoch=45, history=[dict(epoch=e, validation_profit=1.0) for e in range(5, min(n, 100) + 1, 5)]), open(os.path.join(results, "validation_log.json"), "w"))
    torch.save(dict(contract="c", epoch=45, models=dict(actor={"w": torch.ones(3)}, critic={"w": torch.zeros(2)})), os.path.join(models, "joint_checkpoint_45.pt"))
    if os.environ.get("FAKE_SLEEP"):
        open(os.path.join(here, "started_%d" % os.getpid()), "w").write(str(os.getpid())); time.sleep(float(os.environ["FAKE_SLEEP"]))
    if os.environ.get("FAKE_SIGNAL"):
        os.kill(os.getpid(), int(os.environ["FAKE_SIGNAL"])); time.sleep(5)
    sys.exit(int(os.environ.get("FAKE_RC", "0")))
if "--crn_test" in a:
    if int(os.environ.get("FAKE_CRN_RC", "0")):
        sys.stderr.write("boom"); sys.exit(int(os.environ["FAKE_CRN_RC"]))
    if not os.environ.get("FAKE_NOCRN"):
        best = json.load(open(os.path.join(results, "validation_log.json")))["best_epoch"]
        os.makedirs(tests, exist_ok=True)
        json.dump(dict(epoch=best, profits=[1.0] * 20), open(os.path.join(tests, "crn_test_epoch%d.json" % best), "w"))
    sys.exit(0)
'''
LINE = "t3 S1 M2 P0 5"
NAME = "t3_S1_M2_P0_seed5"


@pytest.fixture()
def sim(tmp_path):
    root = tmp_path / "RL_pricing_modified"
    for sub in ("tools", "platform", "configs"):
        (root / sub).mkdir(parents=True)
    for f in ("t2_run", "t2_crn", "post_run", "t2_w25_report", "export_policy"):
        (root / "tools" / (f + ".py")).write_text((REPO / "tools" / (f + ".py")).read_text())
    for f in ("job_packer", "verify_t3"):
        (root / "platform" / (f + ".py")).write_text((REPO / "platform" / (f + ".py")).read_text())
    (root / "main.py").write_text(FAKE_MAIN)
    for f in ("driver_model_v2e_w025.json", "driver_model_m0_v0rules.json"):
        (root / "configs" / f).write_text("{}")
    (tmp_path / "artifacts" / "nyc_driver_params").mkdir(parents=True)
    (tmp_path / "artifacts" / "nyc_driver_params" / "driver_model_v2e_draft.json").write_text("{}")
    (tmp_path / "artifacts" / "v2_runs" / "t2").mkdir(parents=True)
    (root / "platform" / "m.txt").write_text(LINE + "\n")
    g = dict(cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "init", "-q"], **g)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x"], **g)
    return root


def env(**kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith("FAKE_")}
    e.update(PYTHONDONTWRITEBYTECODE="1", **{k: str(v) for k, v in kw.items()})
    return e


def sh(root, script, *args, **kw):
    return subprocess.run([sys.executable, str(root / script)] + list(args), cwd=str(root), env=env(**kw), capture_output=True, text=True)


def packer(root, **kw):
    return sh(root, "platform/job_packer.py", "--manifest", "platform/m.txt", "--device", "cpu", **kw)


def state(root):
    d = root.parent / "artifacts" / "v2_runs" / "packer" / "m_0_1"
    rd = lambda n: (d / n).read_text() if (d / n).exists() else ""   # noqa: E731
    return rd("done.txt"), rd("failed.txt"), rd("packer.log")


def models_dir(root):
    return next((root / "results" / "D" / "models").glob("*"))


def test_training_failure_goes_to_failed_not_done(sim):
    r = packer(sim, FAKE_RC=3, FAKE_EPOCHS=30)
    done, failed, log = state(sim)
    assert r.returncode == 2 and done == "" and LINE in failed and "t2_run exit 3" in failed
    assert sh(sim, "tools/t2_run.py", "--setting", "S1", "--policy", "P0", "--seed", "5", "--t3", "--market", "M2", "--auto_resume", FAKE_RC=3, FAKE_EPOCHS=30).returncode == 3


def test_missing_crn_file_is_not_done(sim):
    r = packer(sim, FAKE_NOCRN=1)
    done, failed, _ = state(sim)
    assert r.returncode == 2 and done == "" and LINE in failed and "post_run exit 1" in failed
    assert not (models_dir(sim) / "policy_best.pt").exists() and (models_dir(sim) / "joint_checkpoint_45.pt").exists()   # checkpoint kept


def test_all_evidence_is_done_and_resubmission_skips(sim):
    r = packer(sim)
    done, failed, _ = state(sim)
    assert r.returncode == 0 and done.split("\n")[0] == LINE and failed == "", r.stderr
    assert (models_dir(sim) / "policy_best.pt").exists() and not (models_dir(sim) / "joint_checkpoint_45.pt").exists()
    v = sh(sim, "platform/verify_t3.py", "--manifest", "platform/m.txt")
    assert v.returncode == 0 and v.stdout.startswith("OK") and NAME in v.stdout
    r2 = packer(sim, FAKE_RC=9, FAKE_EPOCHS=3)   # would fail if the line were run again
    assert r2.returncode == 0 and state(sim)[0] == done and state(sim)[1] == ""


def test_short_last_segment_still_gets_crn_and_export(sim):
    # every fake run lasts only a few seconds (< 600 s): the old finished() filter would have skipped CRN and export.
    # crash first, then resume: the last registry segment is short.
    assert packer(sim, FAKE_RC=1, FAKE_EPOCHS=40).returncode == 2
    assert packer(sim).returncode == 0
    reg = [json.loads(l) for l in (sim.parent / "artifacts" / "v2_runs" / "t2" / "registry.jsonl").read_text().splitlines()]
    assert [x["exit_code"] for x in reg] == [1, 0] and reg[-1]["seconds"] < 600
    assert (models_dir(sim) / "policy_best.pt").exists()
    assert list((sim / "results" / "D" / "tests").glob("*/crn_test_epoch45.json"))


def test_post_run_idempotent_and_exit_codes(sim):
    sh(sim, "tools/t2_run.py", "--setting", "S1", "--policy", "P0", "--seed", "5", "--t3", "--market", "M2")
    args = ("tools/post_run.py", "--setting", "S1", "--market", "M2", "--policy", "P0", "--seed", "5", "--t3", "--w", "0.25")
    assert sh(sim, *args, FAKE_CRN_RC=1).returncode == 1          # evaluation fails -> 1
    assert sh(sim, *args).returncode == 0                          # evaluation + export
    again = sh(sim, *args)
    assert again.returncode == 0 and "already exported" in again.stdout   # full checkpoint gone, policy_best.pt present -> still ok


def test_post_run_unfinished_run_exits_1(sim):
    sh(sim, "tools/t2_run.py", "--setting", "S1", "--policy", "P0", "--seed", "5", "--t3", "--market", "M2", FAKE_RC=1, FAKE_EPOCHS=20)
    r = sh(sim, "tools/post_run.py", "--setting", "S1", "--market", "M2", "--policy", "P0", "--seed", "5", "--t3", "--w", "0.25")
    assert r.returncode == 1 and "not finished" in r.stdout


def test_t2_crn_exit_code(sim):
    sh(sim, "tools/t2_run.py", "--setting", "S1", "--policy", "P0", "--seed", "5", "--t3", "--market", "M2")
    a = ("tools/t2_crn.py", "--setting", "S1", "--policy", "P0", "--start", "warm", "--seed", "5", "--w", "0.25", "--t3", "--market", "M2")
    assert sh(sim, *a, FAKE_CRN_RC=1).returncode == 1
    assert sh(sim, *a).returncode == 0


def test_killed_training_returns_128_plus_signal(sim):
    r = sh(sim, "tools/t2_run.py", "--setting", "S1", "--policy", "P0", "--seed", "5", "--t3", "--market", "M2", FAKE_SIGNAL=9)
    assert r.returncode == 128 + signal.SIGKILL
    rec = json.loads((sim.parent / "artifacts" / "v2_runs" / "t2" / "registry.jsonl").read_text().splitlines()[-1])
    assert rec["exit_code"] == -9


def test_auto_resume_of_finished_run_returns_0(sim):
    sh(sim, "tools/t2_run.py", "--setting", "S1", "--policy", "P0", "--seed", "5", "--t3", "--market", "M2")
    r = sh(sim, "tools/t2_run.py", "--setting", "S1", "--policy", "P0", "--seed", "5", "--t3", "--market", "M2", "--auto_resume", FAKE_RC=9)
    assert r.returncode == 0 and "already finished" in r.stdout


def test_verify_flags_false_done_and_is_read_only(sim):
    packer(sim, FAKE_NOCRN=1)                                   # incomplete evidence
    d = sim.parent / "artifacts" / "v2_runs" / "packer" / "m_0_1"
    (d / "done.txt").write_text(LINE + "\n")                    # as the old packer would have written it
    snap = lambda: sorted(str(p) for p in sim.parent.rglob("*"))   # noqa: E731
    before = snap()
    v = sh(sim, "platform/verify_t3.py", "--manifest", "platform/m.txt", "--tsv")
    assert v.returncode == 1 and v.stdout.splitlines()[1].startswith("FALSE_DONE") and "CRN test file missing" in v.stdout
    assert snap() == before                                     # no file, directory or __pycache__ created
    (d / "done.txt").unlink()
    v = sh(sim, "platform/verify_t3.py", "--manifest", "platform/m.txt")
    assert v.returncode == 0 and v.stdout.startswith("FAIL")    # not in done.txt -> FAIL, not FALSE_DONE


def test_verify_incomplete_run(sim):
    sh(sim, "tools/t2_run.py", "--setting", "S1", "--policy", "P0", "--seed", "5", "--t3", "--market", "M2", FAKE_RC=1, FAKE_EPOCHS=40)
    v = sh(sim, "platform/verify_t3.py", "--manifest", "platform/m.txt")
    assert v.stdout.startswith("INCOMPLETE") and "newest checkpoint 45" in v.stdout


def test_sigterm_marks_interrupted_and_exits_3(sim):
    p = subprocess.Popen([sys.executable, str(sim / "platform" / "job_packer.py"), "--manifest", "platform/m.txt", "--device", "cpu"], cwd=str(sim),
                         env=env(FAKE_SLEEP=60), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 60
    while not list(sim.glob("started_*")) and time.time() < deadline:
        time.sleep(0.2)
    marks = list(sim.glob("started_*"))
    assert marks, "fake training never started"
    child = int(marks[0].read_text())
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=30) == 3
    done, failed, log = state(sim)
    assert done == "" and failed == "" and "INTERRUPTED" in log
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)   # the training process did not outlive the packer
