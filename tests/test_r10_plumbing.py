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
