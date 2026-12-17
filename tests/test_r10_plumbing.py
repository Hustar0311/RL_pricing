"""Round 10: T2_R10 switch of tools/t2_run.py / post_run / queue_run: off = names, preset and arguments exactly as before; on = t10_* runs under before_dispatch with the target-B preset."""
import importlib, os, sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def build(env):
    old = os.environ.pop("T2_R10", None)
    if env:
        os.environ["T2_R10"] = "1"
    try:
        import t2_run
        importlib.reload(t2_run)
        return t2_run.PFX, t2_run.build(SimpleNamespace(setting="S1", policy="P0", start="warm", seed=3, epochs=100, passenger_model="M2", w=0.25, t3=True, market="M2", smoke=False))
    finally:
        os.environ.pop("T2_R10", None)
        if old is not None:
            os.environ["T2_R10"] = old
        import t2_run
        importlib.reload(t2_run)


def test_off_is_unchanged():
    pfx, (name, args) = build(False)
    assert pfx == "t3" and name == "t3_S1_M2_P0_seed3"
    assert "--driver_decision_timing" not in args and "sd_v2e_w025" in args and "t3_static" in args[args.index("--residual_start") + 1]


def test_on_is_before_dispatch_target_b():
    pfx, (name, args) = build(True)
    assert pfx == "t10" and name == "t10_S1_M2_P0_seed3"
    assert args[args.index("--driver_decision_timing") + 1] == "before_dispatch"
    assert args[args.index("--driver_preset") + 1] == "sd_v2e_w025_bdB" and args[args.index("--driver_preset_json") + 1].endswith("driver_model_v2e_w025_bdB.json")
    assert "r10/static_B" in args[args.index("--residual_start") + 1] and args[args.index("-n") + 1].startswith("t10")


def test_r10_start_dir_env(monkeypatch):
    monkeypatch.setenv("T2_R10_START", "r10/proto2")
    pfx, (name, args) = build(True)
    assert "r10/proto2" in args[args.index("--residual_start") + 1]


def test_validation_days_switch(monkeypatch):
    import evaluation as ev
    assert ev.validation_seeds(3) == ev.VALIDATION_SEEDS == (301, 302, 303)
    assert ev.validation_seeds(8) == tuple(range(301, 309)) and not set(ev.validation_seeds(20)) & set(ev.TEST_SEEDS)
    pfx, (name, args) = build(True)
    assert "--validation_days" not in args                      # off by default: argument list unchanged
    monkeypatch.setenv("T2_VAL_DAYS", "8")
    pfx, (name, args) = build(True)
    assert args[args.index("--validation_days") + 1] == "8"


def test_nyc_settings_build(monkeypatch):
    import importlib, sys
    from types import SimpleNamespace
    monkeypatch.setenv("T2_R10", "1"); monkeypatch.setenv("T2_PFX", "t11"); monkeypatch.setenv("T2_R10_START", "r10/proto2_nyc")
    sys.path.insert(0, "tools")
    import t2_run
    importlib.reload(t2_run)
    for st, mk, pol, key, cell in (("N30", "M2", "P2KS", "nyc30_sb", "sb30_M2"), ("N242", "M2", "P1.5S", "nyc242_sb", "sb_M2"), ("O242", "M0", "P0", "nyc242", "orig_M0")):
        name, args = t2_run.build(SimpleNamespace(setting=st, policy=pol, start="warm", seed=1, epochs=100, passenger_model="M2", w=0.25, t3=True, market=mk))
        assert name == "t11_%s_%s_%s_seed1" % (st, mk, pol)
        assert args[args.index("--driver_preset_scenario") + 1] == key and args[args.index("--driver_preset") + 1] == "sd_v2e_w025_bdB"
        assert "--eval_full_horizon" in args and args[args.index("--crn_days") + 1] == "10"
        assert args[args.index("--residual_start") + 1].endswith("r10/proto2_nyc/%s_start_%s.json" % (cell, "P0" if pol == "P0" else "b")), args[args.index("--residual_start") + 1]
    importlib.reload(t2_run)


def test_checkpoint_every_and_replay_flags():
    import subprocess, sys
    base = [sys.executable, "main.py", "--help"]
    out = subprocess.run(base, capture_output=True, text=True).stdout
    assert "--checkpoint_every" in out and "--replay_epochs" in out and "--eval_full_horizon" in out and "--crn_days" in out


def test_single_sided_markets_and_t7_flags():
    import subprocess, sys
    sys.path.insert(0, "tools")
    import r9_gate as G, signal_lib as L
    path = L.ROOT / "configs" / "driver_model_v2e_w025_bdB.json"
    m3 = G.kw_for("S1", "before_dispatch", None, "M3")          # passenger-side BR only: entry on, driver threshold rule
    assert m3["use_passenger_entry_br"] is True and m3["use_driver_online_br"] is False and m3["driver_decision_timing"] == "before_dispatch"
    t3c = G.kw_for("S1", "before_dispatch", 1.6032, "T3c")   # driver-side BR only: entry off, driver BR on
    assert t3c["use_passenger_entry_br"] is False and t3c["use_driver_online_br"] is True and t3c["driver_kappa_mean"] == 1.6032
    out = subprocess.run([sys.executable, "main.py", "--help"], capture_output=True, text=True).stdout
    assert "--eval_override" in out and "--eval_demand_shock" in out and "--eval_driver_shock" in out


def test_round14_settings_and_runs():
    import subprocess, sys, json, os
    sys.path.insert(0, "tools")
    import r10_static as R, signal_lib as L
    # every single-factor setting builds its kw for the markets the plan uses, with the intended deviation only
    base = R.kw_of("S1", "M2")
    for st, field, val in (("S1t05", "beta_driver", 0.5), ("S1t03", "beta_driver", 0.3), ("S1t01", "beta_driver", 0.1)):
        kw = R.kw_of(st, "M2"); assert kw[field] == val and kw["driver_decision_timing"] == "before_dispatch" and kw["use_passenger_entry_br"] is True
    for st in ("S1f24", "S1f48", "S1r1", "S1r2", "S1r3"):
        kw = R.kw_of(st, "M2"); assert kw["beta_driver"] == base["beta_driver"] and kw["driver_kappa_mean"] == base["driver_kappa_mean"]
        assert L.SETTINGS[st]["folder"].exists(), st
    assert R.kw_of("S1r2", "M0")["use_driver_online_br"] is False and R.kw_of("S1r3", "M3")["use_passenger_entry_br"] is True
    assert R.kw_of("S1r1", "T3c")["use_passenger_entry_br"] is False and R.kw_of("S1r1t01", "M2")["beta_driver"] == 0.1
    assert len(__import__("numpy").load(str(L.SETTINGS["S1f24"]["folder"] / "vp.npy"))) == 24 and len(__import__("numpy").load(str(L.SETTINGS["S1f48"]["folder"] / "vp.npy"))) == 48
    # the benchmark's own preset files are untouched by the new file (new settings only in the f2 file)
    for f, pn in (("driver_model_v2e_w025.json", "sd_v2e_w025"), ("driver_model_v2e_w025_bdB.json", "sd_v2e_w025_bdB")):
        assert "S1t03" not in json.loads((L.ROOT / "configs" / f).read_text())["presets"][pn]["scenarios"]
    # dry runs of the U3 variants
    env = dict(os.environ, T2_R10="1", T2_PFX="t14", T2_R10_START="r10/proto2")
    import t2_run as T
    from types import SimpleNamespace
    for st, pol in (("S1", "P1.5SC"), ("S1r1", "P1.5S")):
        name, args = T.build(SimpleNamespace(setting=st, policy=pol, start="warm", seed=1, epochs=100, passenger_model="M2", w=0.25, t3=True, market="M2"))
        assert name.startswith("t14_" + st) or name.startswith("t12_" + st) or name.startswith(os.environ.get("T2_PFX", "t") ), name
        if pol == "P1.5SC": assert "_start_P1.json" in args[args.index("--residual_start") + 1]


def test_round15_settings_and_variants(monkeypatch):
    import sys, json
    sys.path.insert(0, "tools")
    import numpy as np, r10_static as R, signal_lib as L, t2_run as T
    from types import SimpleNamespace
    base = R.kw_of("S1", "M2")
    kap = json.loads((L.WORK / "artifacts/v2_runs/r11/f2b_kappa.json").read_text())
    for fam in ("m525", "c05", "c025"):
        for r in range(4):
            st = "S1%s" % fam + ("r%d" % r if r else ""); kw = R.kw_of(st, "M2")
            assert kw["beta_driver"] == base["beta_driver"] and abs(kw["driver_kappa_mean"] - round(kap["S1" + fam]["kmean_B"], 4)) < 1e-9, st   # theta_d untouched, kappa of the seed-0 calibration
            assert L.SETTINGS[st]["folder"].exists() and L.SETTINGS[st]["preset_file"] == L.F2B_FILE
    for r in (1, 2, 3):
        for k, n in (("f24", 24), ("f48", 48)):
            st = "S1r%d%s" % (r, k); assert len(np.load(str(L.SETTINGS[st]["folder"] / "vp.npy"))) == n and R.kw_of(st, "M2")["driver_kappa_mean"] == base["driver_kappa_mean"]
    # the distribution scenarios differ from their base instance only in the intended field (tools/r15_settings.py check)
    import r15_settings as S
    S.check()
    for f, pn in (("driver_model_v2e_w025.json", "sd_v2e_w025"), ("driver_model_v2e_w025_bdB.json", "sd_v2e_w025_bdB")):
        assert "S1c05" not in json.loads((L.ROOT / "configs" / f).read_text())["presets"][pn]["scenarios"]
    # RL variants differ only in the share-row actor lr multiplier
    got = {}
    for k_, v_ in dict(T2_R10="1", T2_PFX="t15", T2_R10_START="r10/proto2").items(): monkeypatch.setenv(k_, v_)
    monkeypatch.setattr(T, "R10", True); monkeypatch.setattr(T, "PFX", "t15")
    for pol in ("P1.5SC", "P1.5SClr03", "P1.5SClr1"):
        name, args = T.build(SimpleNamespace(setting="S1", policy=pol, start="warm", seed=1, epochs=100, passenger_model="M2", w=0.25, t3=True, market="M2"))
        got[pol] = (args[args.index("--share_actor_lr_scale") + 1], args[args.index("--share_residual_clip") + 1], args[args.index("--residual_start") + 1])
    assert got["P1.5SC"][0] == "0.1" and got["P1.5SClr03"][0] == "0.3" and got["P1.5SClr1"][0] == "1.0"
    assert len({v[1:] for v in got.values()}) == 1 and got["P1.5SC"][2].endswith("_start_P1.json")
