#!/usr/bin/env python
"""Round 20: extract the network weights of a full or light joint checkpoint into weights_epoch<N>.pt (+ .json), so that the full checkpoint (replay buffer, environment, optimiser state) can be deleted.
weights_epoch<N>.pt = {version, contract, epoch, models: {actor, actor_target, critic, critic_target[, kappa]}, held_share, epsilon, noise, source}  -- same layout as policy_best.pt (tools/export_policy.py)
plus the two target networks; joint_checkpoint.load_checkpoint(training=False) loads it (file name weights_epoch<N>.pt next to the checkpoint).  Optimiser state, replay, environment and RNG are dropped.
The .json records source path / size / sha256, output sha256 and every tensor shape.
  python tools/extract_weights.py --src <joint_checkpoint_N.pt> [--out_dir DIR]          one checkpoint
  python tools/extract_weights.py --scan ROOT [--scan ROOT2 ...] --out_root OUT          every joint_checkpoint_*.pt under the roots, output mirrors the path relative to --base (default the root's parent)
Existing, verified outputs are skipped.  torch.load uses mmap, so the replay storages of a ~57 GB checkpoint are not read into memory."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # full checkpoints pickle the environment (sim.py classes), so the repository must be importable

KEYS = ("actor", "actor_target", "critic", "critic_target", "kappa")


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def load(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    except Exception:   # older torch / non-zip file: plain load
        return torch.load(str(path), map_location="cpu", weights_only=False)


def extract(src, out_dir, hash_source=True):
    """-> (message, out_path or None)"""
    src = Path(src); out_dir = Path(out_dir)
    p = load(src)
    ep = int(p["epoch"])
    out = out_dir / "weights_epoch{}.pt".format(ep); meta = out_dir / "weights_epoch{}.json".format(ep)
    models = {k: p["models"][k] for k in KEYS if k in p["models"]}
    if "actor" not in models or "critic" not in models:
        return "FAILED: {} has no actor/critic".format(src), None
    models = {k: {n: t.detach().cpu().clone() for n, t in sd.items()} for k, sd in models.items()}   # clone: detach from the mmap before the source is touched again
    payload = dict(version=1, contract=p["contract"], epoch=ep, models=models, held_share=p.get("held_share"), epsilon=p.get("epsilon"), noise=p.get("noise"),
                   source=dict(path=str(src), light=bool(p.get("light", False)), size=src.stat().st_size))
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp))
    back = torch.load(str(tmp), map_location="cpu", weights_only=False)
    for k, sd in models.items():
        for n, t in sd.items():
            if not torch.equal(t, back["models"][k][n]) or not torch.equal(t, p["models"][k][n].cpu()):
                tmp.unlink()
                return "FAILED: tensor {}.{} differs".format(k, n), None
    os.replace(tmp, out)
    info = dict(source=str(src), source_size=src.stat().st_size, source_light=bool(p.get("light", False)), source_sha256=sha256(src) if hash_source else None,
                epoch=ep, output=str(out), output_size=out.stat().st_size, output_sha256=sha256(out), extracted=time.strftime("%F %T"),
                shapes={k: {n: list(t.shape) for n, t in sd.items()} for k, sd in models.items()})
    meta.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return "epoch {}: {:.1f} GB -> {:.1f} MB".format(ep, info["source_size"] / 1e9, info["output_size"] / 1e6), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src"); ap.add_argument("--out_dir"); ap.add_argument("--scan", action="append", default=[]); ap.add_argument("--out_root"); ap.add_argument("--base", help="output path = out_root / (checkpoint folder relative to BASE); default: the parent of each --scan root")
    ap.add_argument("--no_source_hash", action="store_true")
    a = ap.parse_args()
    jobs = []
    if a.src:
        jobs.append((Path(a.src), Path(a.out_dir or Path(a.src).parent)))
    for root in a.scan:
        root = Path(root)
        for f in sorted(root.rglob("joint_checkpoint_*.pt")):
            jobs.append((f, Path(a.out_root) / f.parent.relative_to(Path(a.base) if a.base else root.parent)))
    bad = 0
    for src, od in jobs:
        n = int(src.stem.rsplit("_", 1)[1])
        if (od / "weights_epoch{}.json".format(n)).exists() and (od / "weights_epoch{}.pt".format(n)).exists():
            print("skip (exists)", src, flush=True); continue
        t0 = time.time()
        msg, out = extract(src, od, not a.no_source_hash)
        bad += out is None
        print("{} {}  [{:.0f}s]  {}".format("OK  " if out else "FAIL", src, time.time() - t0, msg), flush=True)
    print("done:", len(jobs), "checkpoints,", bad, "failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
