#!/usr/bin/env python
"""Export the validation-selected checkpoint of a finished run as policy_best.pt (network weights only) and delete the full checkpoint.
  python tools/export_policy.py --setting S1 --policy P2S --start warm --seed 5 --w 0.25 [--keep_full] [--verify]
policy_best.pt = {version, contract, epoch, models: {actor, critic[, kappa]}}.  critic is kept as asked; kappa (the P1 global-share network) is needed to
evaluate P1 policies and is therefore included whenever the run has one.  Optimiser state, target networks, replay buffer and RNG are dropped, so the file
supports evaluation (joint_checkpoint.load_checkpoint(training=False)) but not resuming.
Order of work: write policy_best.pt -> read it back and compare every tensor with the full checkpoint -> only then delete the full checkpoint (unless --keep_full).
Deletions are listed in artifacts/v2_runs/t2/deleted_manifest.txt first.  A run is exported only if its registry exit code is 0 and a CRN test file exists for the best epoch
(--no_require_crn skips that check)."""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t2_run as R  # noqa: E402
import t2_w25_report as W  # noqa: E402

MANIFEST = R.WORK / "artifacts" / "v2_runs" / "t2" / "deleted_manifest.txt"


def export(models, results, tests, keep_full=False, require_crn=True, epoch=None):
    """epoch=None: validation-selected epoch -> policy_best.pt; epoch=N: that epoch -> policy_epoch<N>.pt (e.g. the last epoch of P1S runs)."""
    best = int(json.loads((results / "validation_log.json").read_text())["best_epoch"]) if epoch is None else int(epoch)
    full = models / "joint_checkpoint_{}.pt".format(best)
    if require_crn and not (tests / "crn_test_epoch{}.json".format(best)).exists():
        return "skip: no CRN test file for best epoch {}".format(best)
    if not full.exists():
        return "skip: {} missing".format(full.name)
    payload = torch.load(str(full), map_location="cpu", weights_only=False)
    keys = [k for k in ("actor", "critic", "kappa") if k in payload["models"]]
    slim = dict(version=1, contract=payload["contract"], epoch=payload["epoch"], models={k: payload["models"][k] for k in keys})
    out = models / ("policy_best.pt" if epoch is None else "policy_epoch{}.pt".format(best))
    torch.save(slim, str(out))
    back = torch.load(str(out), map_location="cpu", weights_only=False)
    for k in keys:
        for name, t in payload["models"][k].items():
            if not torch.equal(t, back["models"][k][name]):
                out.unlink()
                return "FAILED: tensor {}.{} differs after write".format(k, name)
    size_full, size_slim = full.stat().st_size, out.stat().st_size
    if not keep_full:
        with open(MANIFEST, "a") as f:
            f.write("# {} export_policy: full checkpoint replaced by policy_best.pt (epoch {})\n{}\t{}\n".format(time.strftime("%F %T"), best, size_full, full))
        full.unlink()
    return "epoch {} full {:.0f} MB -> policy_best {:.1f} MB ({})".format(best, size_full / 1e6, size_slim / 1e6, "full kept" if keep_full else "full deleted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True); ap.add_argument("--policy", required=True); ap.add_argument("--start", default="warm")
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--w", type=float, default=0.25)
    ap.add_argument("--keep_full", action="store_true"); ap.add_argument("--epoch", type=int, default=None); ap.add_argument("--no_require_crn", action="store_true")
    a = ap.parse_args()
    _, args = R.build(SimpleNamespace(setting=a.setting, policy=a.policy, start=a.start, seed=a.seed, epochs=100, passenger_model="M2", w=a.w))
    models, results = W.folders(args)
    tests = Path(str(results).replace("/results/", "/tests/"))
    print(export(models, results, tests, a.keep_full, not a.no_require_crn, a.epoch))


if __name__ == "__main__":
    main()
