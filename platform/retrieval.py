#!/usr/bin/env python
"""Round 11: lists the files to retrieve from the platform (run ON the platform, from RL_pricing_modified).  Writes a path list for `tar -czf out.tgz -T list` (paths relative to $RLP_ROOT).
  python platform/retrieval.py --prefix t11 --out ../retrieve_t11.txt [--include-static]   (t12: --prefix t12 --include-static)
Retrieved:  policy_best.pt of each run, tests/**/crn_test_epoch*.json, results/**/{validation_log.json, train_log_100.csv, training_diagnostics_100.json, metadata.json},
            artifacts/v2_runs/registry.jsonl, artifacts/v2_runs/packer/**/{done.txt, failed.txt, packer.log}, and with --include-static the NYC static cells (*.json except *_cache.json).
NEVER retrieved: joint_checkpoint_*.pt / memory_*.pickle / actor_* / critic_* (full checkpoints and replay buffers stay on the platform, 2 TB quota), caches, raw data."""
import argparse
import re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default="t11"); ap.add_argument("--out", required=True); ap.add_argument("--include-static", action="store_true")
a = ap.parse_args()
root = Path(__file__).resolve().parents[2]
keep = []
for res in sorted((root / "RL_pricing_modified" / "results").rglob("*")) if (root / "RL_pricing_modified" / "results").exists() else []:
    if not res.is_file():
        continue
    s = str(res)
    if not re.search(r"_%s[A-Za-z0-9]*W25" % re.escape(a.prefix), s):   # run tag = PFX + variant + W25 (+ s<seed>)
        continue
    n = res.name
    if n == "policy_best.pt" or n.startswith("crn_test_epoch") or n in ("validation_log.json", "metadata.json") or n in ("demand_digest.jsonl", "update_stats.jsonl", "action_stats.jsonl") or re.fullmatch(r"train_log_(12|30|100)\.csv|training_diagnostics_(12|30|100)\.json", n):   # round 17: also the 12-epoch gates (one file per epoch is written; only the last one is kept)
        keep.append(res)
for extra in [root / "artifacts" / "v2_runs" / "registry.jsonl", root / "artifacts" / "v2_runs" / "t2" / "registry.jsonl"] + sorted((root / "artifacts" / "v2_runs" / "packer").rglob("*.txt")) + sorted((root / "artifacts" / "v2_runs" / "packer").rglob("*.log")):
    if extra.exists():
        keep.append(extra)
keep += [p for p in sorted((root / "artifacts" / "v2_runs" / "t2").glob("%s_*.log" % a.prefix))]   # round 17: run logs (per-epoch times, memory) of the prefix
if a.include_static:   # round 18: share-floor static search (cpu_t18_floor)
    keep += [p for p in sorted((root / "artifacts" / "v2_runs" / "r18").glob("*.json")) if not p.name.endswith("_cache.json")]
if a.include_static:
    keep += [p for p in sorted((root / "artifacts" / "v2_runs" / "r10" / "proto2_nyc").glob("*.json")) if not p.name.endswith("_cache.json")]
if a.include_static:   # round 11 follow-up (t12): proto-v2 cells of the single-sided, S2/S3 and disclosure searches (files created by the jsub jobs; existing cells are overwritten by identical content only)
    keep += [p for p in sorted((root / "artifacts" / "v2_runs" / "r10" / "proto2").glob("*.json")) if re.search(r"(_M3|_T3c|^S[23]_M2|_disc|_pmax|^S1[tfrmc]|_near)", p.name) and not p.name.endswith("_cache.json")]
Path(a.out).write_text("".join(str(p.relative_to(root)) + "\n" for p in keep))
print(len(keep), "files ->", a.out)
