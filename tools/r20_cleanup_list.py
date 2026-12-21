#!/usr/bin/env python
"""Round 20: build the platform deletion list (NOTHING is deleted here).  Writes per-category path lists (path <TAB> size) and a summary table.
  python tools/r20_cleanup_list.py --inventory .../inventory_r20.tsv --out_dir .../cleanup
Categories (A-H, see platform/plans/CLEANUP_LIST.md for the reasons).  Paths are relative to $RLP_ROOT."""
import argparse, collections, re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--inventory", required=True); ap.add_argument("--out_dir", required=True)
a = ap.parse_args()
rows = []
for l in open(a.inventory):
    p = l.rstrip("\n").split("\t")
    if len(p) == 4 and p[3] != "DIR": rows.append((p[0], int(p[1])))
last = {}
for r, s in rows:
    m = re.fullmatch(r"(.*)/(train_log|training_diagnostics)_(\d+)\.(csv|json)", r)
    if m: last[(m.group(1), m.group(2))] = max(last.get((m.group(1), m.group(2)), -1), int(m.group(3)))
C = collections.defaultdict(list)
for r, s in rows:
    n = r.rsplit("/", 1)[-1]
    if re.fullmatch(r"joint_checkpoint_\d+\.pt", n) and s > (150 << 20):
        C["B_timing_archive_full_ckpt" if r.startswith("timing_archive/") else "A_results_full_ckpt"].append((r, s))
    elif re.fullmatch(r"(actor|critic|kappa)_optim_\d+\.pkl", n) and "/models/" in r: C["C_optimizer_pkl"].append((r, s))
    elif re.fullmatch(r"(actor|actor_target|critic|critic_target|kappa)_\d+\.pkl", n) and "/models/" in r: C["D_per_epoch_weight_pkl"].append((r, s))
    elif re.fullmatch(r"(train_log|training_diagnostics)_(\d+)\.(csv|json)", n) and "/" in r:
        m = re.fullmatch(r"(.*)/(train_log|training_diagnostics)_(\d+)\.(csv|json)", r)
        if last[(m.group(1), m.group(2))] != int(m.group(3)): C["E_intermediate_epoch_logs"].append((r, s))
    elif n.startswith("events.out.tfevents"): C["F_tensorboard_events"].append((r, s))
    elif r.startswith("timing_archive/") and not re.fullmatch(r"joint_checkpoint_\d+\.pt", n) and s > (50 << 20): C["B_timing_archive_other_large"].append((r, s))
    elif r.startswith("tmp/") and re.search(r"\.(tgz|tar\.gz)$", n): C["G_tmp_tarballs"].append((r, s))
    elif r.startswith("tmp/") and re.search(r"\.(whl|sh)$", n): C["H_tmp_install_wheels"].append((r, s))
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
L = ["| 类别 | 文件数 | 大小 GB |", "|---|---|---|"]
for k in sorted(C):
    (out / (k + ".txt")).write_text("".join("%s\t%d\n" % x for x in sorted(C[k])))
    L.append("| %s | %d | %.2f |" % (k, len(C[k]), sum(s for _, s in C[k]) / 1e9))
L.append("| 合计 | %d | %.2f |" % (sum(len(v) for v in C.values()), sum(s for v in C.values() for _, s in v) / 1e9))
(out / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
