"""Round 36: two fixed days that must come out as on the local machine (one with the new driver-phase switch on)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import r29  # noqa: E402
import r34  # noqa: E402

EXPECT = dict(g16=40830.08528, spread60=39473.52292)        # local values
ROOT = r29.ROOT.parent
plan = [[1.35] * 4, [0.306] * 4]
out = {}
for name, market, override in (("g16", "r32_g16", {}),
                               ("spread60", None, dict(chen_ratio_window=60, driver_decision_period=60, driver_phase_spread=True))):
    r29.OVERRIDE.clear()
    r29.OVERRIDE.update(override)
    r29.load_market(Path(sys.argv[1]) / name, str(ROOT / "scenarios" / market) if market else None)
    out[name] = r34.day_job(dict(kind="single", b="rational", sides=2, seed=20261229, spec=dict(theta=plan), warm=plan))["profit"]
    print("check day", name, repr(out[name]), flush=True)
    if EXPECT[name] is not None:
        assert abs(out[name] / EXPECT[name] - 1) < 1e-9, (name, out[name], EXPECT[name])
