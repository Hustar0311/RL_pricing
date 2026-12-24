"""The round-25 market (scenario supply_binding, S1 x M2, preset sd_v2e_w025_bdB, before_dispatch) as main.py builds it.

main.py is run in training mode inside a scratch folder and stopped where training would start, so the environment
configuration is the one of the training runs, not a second copy of it."""
import copy
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


class _Stop(BaseException):
    pass


def load(scratch, extra=""):
    """-> dict(args, td, tt, vp, train_rates, test_rates).  ``scratch`` receives the empty run folders main.py creates."""
    os.environ.update(T2_R10="1", T2_R10_START="r10/proto2", T2_PFX="market", T2_VAL_DAYS="8", T2_EXTRA=extra)
    import t2_run
    import joint_training
    _, argv = t2_run.build(SimpleNamespace(setting="S1", policy="P1.5SC", start="warm", seed=1, epochs=100,
                                           passenger_model="M2", w=0.25, t3=True, market="M2"))
    found = {}

    def capture(env, controller, train_rates, writer, args, val_rates=None):
        found.update(args=args, td=env.travel_distance, tt=env.travel_time, vp=env.veh_profiles,
                     train_rates=train_rates, test_rates=val_rates)
        raise _Stop

    scratch = Path(scratch).resolve()
    cwd = scratch / "RL_pricing_modified"
    cwd.mkdir(parents=True, exist_ok=True)
    link = scratch / "scenarios"
    if not link.exists():
        link.symlink_to(WORK / "scenarios")
    saved = os.getcwd(), sys.argv, joint_training.train_joint
    joint_training.train_joint = capture
    os.chdir(cwd)
    sys.argv = [str(ROOT / "main.py")] + argv
    try:
        runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
    except _Stop:
        pass
    finally:
        os.chdir(saved[0])
        sys.argv, joint_training.train_joint = saved[1], saved[2]
    if not found:
        raise RuntimeError("main.py ended before training started")
    # raw scenario arrays: the fleet profile before any floor the environment applies
    return found


def config(market, seed, **changes):
    cfg = SimpleNamespace(**copy.deepcopy(vars(market["args"])))
    cfg.br_random_seed = seed
    for key, value in changes.items():
        setattr(cfg, key, value)
    return cfg
