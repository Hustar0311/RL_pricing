#!/usr/bin/env python
"""Round 22: run main.py unchanged, additionally saving the actor every 5 epochs (price_only runner saves only at the end).
  python tools/r22_run.py <main.py arguments>   (cwd = run folder)"""
import runpy, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import center  # noqa

torch.set_num_threads(1)
_decay = center.Platform.decay_searching_variance
epoch = [0]


def decay(self):   # called exactly once at the end of every training epoch
    _decay(self)
    epoch[0] += 1
    if epoch[0] % 5 == 0:
        Path("actors").mkdir(exist_ok=True)
        torch.save(self.pricer.actor.state_dict(), "actors/actor_%d.pt" % epoch[0])


center.Platform.decay_searching_variance = decay
sys.argv = [str(ROOT / "main.py")] + sys.argv[1:]
runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
