"""Round 17: NYC step-1 plans.  The RL jobs are the t2_run variants P0 / P1S3 on N30 (nyc30_sb), warm starts from the protocol-v2 NYC start files."""
import json, sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def test_nyc_rl_args(monkeypatch, tmp_path):
    import importlib
    for k, v in dict(T2_R10="1", T2_PFX="t17", T2_R10_START="r17/gate_start", T2_VAL_DAYS="8", T2_VAL_EVERY="5").items(): monkeypatch.setenv(k, v)
    import t2_run as T
    importlib.reload(T)
    got = {}
    for pol in ("P0", "P1S3"):
        name, a = T.build(SimpleNamespace(setting="N30", policy=pol, start="warm", seed=2, epochs=100, passenger_model="M2", w=0.25, t3=True, market="M2"))
        got[pol] = a
        assert name == "t17_N30_M2_%s_seed2" % pol
        assert a[a.index("--driver_preset_scenario") + 1] == "nyc30_sb" and "--eval_full_horizon" in a and a[a.index("--crn_days") + 1] == "10"
        assert a[a.index("--val_every") + 1] == "5" and a[a.index("--validation_days") + 1] == "8" and a[a.index("--n_epochs") + 1] == "100"
        assert a[a.index("--driver_decision_timing") + 1] == "before_dispatch" and "--residual_zero_init" in a
    assert got["P0"][got["P0"].index("--residual_start") + 1].endswith("sb30_M2_start_P0.json")
    assert got["P1S3"][got["P1S3"].index("--residual_start") + 1].endswith("sb30_M2_start_P1.json")
    assert got["P1S3"][got["P1S3"].index("--kappa_lr") + 1] == "0.0003" and got["P1S3"][got["P1S3"].index("--share_policy") + 1] == "P1" and got["P0"][got["P0"].index("--share_policy") + 1] == "P0"


def test_plan_files_exist():
    for n in ("cpu_t17_static_sb242", "cpu_t17_static_sb30", "cpu_t17_static_orig", "gpu_t17_gate", "gpu_t17_c_s1", "gpu_t17_c_s2", "gpu_t17_c_s3"):
        t = (ROOT / "platform/jsub" / (n + ".jsub")).read_text()
        assert "#JSUB -J " + n in t and "~/rlp" not in t
    assert "--nyc sb " in (ROOT / "platform/jsub/cpu_t17_static_sb242.jsub").read_text() and "--nyc orig " in (ROOT / "platform/jsub/cpu_t17_static_orig.jsub").read_text()
    jobs = json.loads((ROOT / "platform/plans/t17_gate.json").read_text())["jobs"]
    assert [j["name"] for j in jobs] == ["gate_N30_M2_P0", "gate_N30_M2_P1S3", "gate_N242_M2_P1S3"]
    for k in (1, 2, 3):
        assert (ROOT / ("platform/manifests/t17_c_s%d.txt" % k)).read_text().split("\n")[:2] == ["t3 N30 M2 P0 %d" % k, "t3 N30 M2 P1S3 %d" % k]


def test_c_ckpt_every_divides_val_every():
    import re
    for k in (1, 2, 3):
        t = open("platform/jsub/gpu_t17_c_s%d.jsub" % k).read()
        v = int(re.search(r"T2_VAL_EVERY=(\d+)", t).group(1)); c = int(re.search(r"T2_CKPT_EVERY=(\d+)", t).group(1))
        assert c == 1 or v % c == 0
