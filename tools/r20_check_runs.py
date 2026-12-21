#!/usr/bin/env python
"""Round 20: per-run completeness check of the retrieved files (local, read-only).
  python tools/r20_check_runs.py --inventory .../inventory_r20.tsv --out .../run_check.md
A run = (scenario folder, TD3_* run folder, config folder) found under RL_pricing_modified/results/**/{models,results}/ or timing_archive/results_tree/** on the platform.
A run is OK if locally (artifacts/platform_retrieved/*, same relative path) it has: train_log (last epoch), validation_log.json (or runtime_summary for timing runs), metadata.json, a CRN file for validation-selected runs, and a loadable weight file (policy_best.pt / policy_epoch*.pt / weights_epoch*.pt).
Runs with no weights on the platform at all (e.g. timing runs without a checkpoint) are listed separately."""
import argparse, collections, re
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
RET = WS / "artifacts" / "platform_retrieved"
ap = argparse.ArgumentParser(); ap.add_argument("--inventory", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
local = set()
for b in RET.iterdir():
    if b.is_dir() and not b.name.startswith("_"):
        for f in b.rglob("*"):
            if f.is_file(): local.add(str(f.relative_to(b)))
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for l in open(a.inventory):
    p = l.rstrip("\n").split("\t")
    rel = p[0]
    m = re.search(r"^(.*?)/(models|results|tests)/(TD3_[^/]+)/([^/]+)/([^/]+)$", rel)
    if not m: continue
    base, kind, run, cfg, name = m.groups()
    runs[(base, run, cfg)][kind].append((name, rel))


def logs(items, pat):
    nums = [(int(re.search(r"_(\d+)\.", n).group(1)), r) for n, r in items if re.fullmatch(pat, n)]
    return max(nums)[1] if nums else None


rows, bad = [], []
for (base, run, cfg), d in sorted(runs.items()):
    names = {k: {n for n, _ in v} for k, v in d.items()}
    ck = [r for n, r in d.get("models", []) if re.fullmatch(r"joint_checkpoint_\d+\.pt", n)]
    tl = logs(d.get("results", []), r"train_log_\d+\.csv")
    r = dict(run=re.sub(r"TD3_CNN_perm_auto_Gaussian_0_0_|_BR_.*", "", run), where=("timing_archive" if base.startswith("timing_archive") else "results"), scen=base.split("/")[-1][:28],
             ckpt=len(ck), weights=any(re.fullmatch(r"(weights_epoch\d+\.pt|policy_best\.pt|policy_epoch\d+\.pt)", n) for n in names.get("models", ())),
             train_log=bool(tl) and tl in local, valid=("validation_log.json" in names.get("results", ())), meta=("metadata.json" in names.get("results", ())),
             crn=any(n.startswith("crn_test_epoch") for n in names.get("tests", ())))
    # the weight file may exist only as the extracted weights_epoch*.pt (r20_weights batch) -> look it up locally by run folder name
    w_local = any(("/%s/%s/" % (run, cfg)) in x and re.search(r"weights_epoch\d+\.pt$|policy_best\.pt$|policy_epoch\d+\.pt$", x) for x in local)
    r["weights_local"] = w_local
    r["tl_local"] = bool(tl) and tl in local
    r["valid_local"] = r["valid"] and any(("/%s/%s/validation_log.json" % (run, cfg)) in x for x in local)
    r["meta_local"] = r["meta"] and any(("/%s/%s/metadata.json" % (run, cfg)) in x for x in local)
    r["crn_local"] = r["crn"] and any(("/%s/%s/crn_test_epoch" % (run, cfg)) in x for x in local)
    rows.append(r)
need_w = [r for r in rows if r["ckpt"] or r["weights"]]
L = ["# 第二十轮：每个运行的取回完整性", "", "运行总数 %d（`results` %d，`timing_archive` %d）；有检查点或策略权重的 %d 个。" % (len(rows), sum(r["where"] == "results" for r in rows), sum(r["where"] != "results" for r in rows), len(need_w)), "",
     "| 项 | 平台上有 | 本机有 |", "|---|---|---|",
     "| 可加载权重（weights_epoch / policy_best / policy_epoch） | %d | %d |" % (sum(1 for r in rows if r["ckpt"] or r["weights"]), sum(r["weights_local"] for r in rows)),
     "| 最后一轮 train_log | %d | %d |" % (sum(1 for r in rows if r["train_log"] or r["tl_local"] or r["ckpt"]), sum(r["tl_local"] for r in rows)),
     "| validation_log.json | %d | %d |" % (sum(r["valid"] for r in rows), sum(r["valid_local"] for r in rows)),
     "| metadata.json | %d | %d |" % (sum(r["meta"] for r in rows), sum(r["meta_local"] for r in rows)),
     "| CRN 测试文件 | %d | %d |" % (sum(r["crn"] for r in rows), sum(r["crn_local"] for r in rows)), "",
     "## 不完整的运行（有检查点或权重，但本机缺其中一项）", "", "| 运行 | 位置 | 场景 | 检查点数 | 缺 |", "|---|---|---|---|---|"]
for r in rows:
    if not (r["ckpt"] or r["weights"]): continue
    miss = [n for n, ok in (("权重", r["weights_local"]), ("train_log", r["tl_local"]), ("validation_log", r["valid_local"] or not r["valid"]), ("metadata", r["meta_local"] or not r["meta"])) if not ok]
    if r["crn"] and not r["crn_local"]: miss.append("CRN")
    if miss:
        bad.append(r); L.append("| %s | %s | %s | %d | %s |" % (r["run"], r["where"], r["scen"], r["ckpt"], "、".join(miss)))
L += ["", "不完整 %d 个。" % len(bad)]
Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[:20]))
