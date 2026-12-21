#!/usr/bin/env python
"""Round 20: compare the platform inventory (platform/inventory_r20.py output) with the local retrieved files; writes a report and the retrieval list.  Local, read-only.
  python tools/r20_compare.py --inventory INVENTORY.tsv --out_dir artifacts/platform_retrieved/_inventory [--extra_local DIR ...]
A platform file is 'local' if a file with the same relative path exists under artifacts/platform_retrieved/<any batch>/ (the batch folder name is not part of the path), or, for
artifacts/ paths, in the local workspace, with the same size (and the same sha256 when the inventory has one).  Outputs in --out_dir:
  inventory_report.md   category totals, per-run table, only-on-platform list, timing_archive section, size of the retrieval set
  retrieve_list.txt     platform paths (relative to $RLP_ROOT, '~/..' for $HOME files) that are WANTED and not yet local, one per line (feed to tar -T)
  retrieve_size.txt     file count and bytes of that list
Retrieval rules (RETRIEVE_PLAN.md section 3): logs, CRN files, policy_best / policy_epoch / weights_epoch, light checkpoints (<= 150 MB), static-search cells and caches, registry / packer, job .out/.err,
jsub scripts, COMMIT files, env_record, weights_r20; timing_archive: all of that except full checkpoints, replay and anything > 300 MB.  Never: full checkpoints, memory_*.pickle, actor_* / critic_* dumps, tmp/."""
import argparse, collections, hashlib, re, sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
RET = WS / "artifacts" / "platform_retrieved"
LIGHT_MAX = 150 << 20
BIG = 300 << 20


def classify(rel, size):
    n = rel.rsplit("/", 1)[-1]
    if rel.endswith("/"): return "dir"
    if re.fullmatch(r"joint_checkpoint_\d+\.pt", n): return "ckpt_light" if size <= LIGHT_MAX else "ckpt_full"
    if n == "policy_best.pt" or re.fullmatch(r"policy_epoch\d+\.pt", n): return "policy"
    if re.fullmatch(r"weights_epoch\d+\.(pt|json)", n): return "weights"
    if n.startswith("memory_") or re.match(r"(actor|critic)", n) and n.endswith((".pt", ".pth", ".pickle")): return "replay_or_dump"
    if re.fullmatch(r"crn_test_epoch\d+\.json", n): return "crn"
    if re.fullmatch(r"(train_log|training_diagnostics)_\d+\.(csv|json)", n): return "log_epoch"   # one file per epoch, cumulative: only the last one of a folder is wanted (see main)
    if re.match(r"(validation_log)", n) or n == "metadata.json": return "log"
    if n.endswith("_cache.json"): return "static_cache"
    if rel.startswith("artifacts/") and n.endswith((".json", ".jsonl", ".txt", ".csv", ".md")): return "static_or_registry"
    if n.endswith((".out", ".err")): return "job_log"
    if n.endswith(".jsub") or n.startswith("COMMIT"): return "script_commit"
    if rel.startswith(("env_record/", "weights_r20/")): return "env_or_weights"
    if n.endswith(".log"): return "log"
    if n.endswith((".tgz", ".tar.gz", ".tar")): return "tarball"
    return "other"


WANT = {"policy", "weights", "crn", "log", "static_cache", "static_or_registry", "job_log", "script_commit", "env_or_weights", "ckpt_light"}


def wanted(rel, size, cat):
    if rel.startswith("tmp/") or rel.startswith("miniconda3/"): return False
    if cat in ("ckpt_full", "replay_or_dump", "tarball", "dir"): return False
    if size > BIG: return False
    if cat == "other": return rel.startswith("timing_archive/") and size < (50 << 20) and not re.search(r"\.(npy|npz|pickle|pkl)$", rel)
    return cat in WANT


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def tag(rel):
    for comp in rel.split("/"):
        if "W25" in comp:
            m = re.search(r"_([a-z]+\d+[a-z]*)(?=S\d|W25|_)", comp) or re.search(r"([a-z]+\d+[a-z]*)W25", comp)
            return (m.group(1) if m else "?") + " / " + comp
    if rel.endswith((".out", ".err")): return "(job .out/.err)"
    if rel.startswith("~/"): return "(~ files)"
    return "(" + "/".join(rel.split("/")[:2]) + ")"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--inventory", required=True); ap.add_argument("--out_dir", required=True); ap.add_argument("--extra_local", nargs="*", default=[])
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    local = collections.defaultdict(list)   # rel path -> [file]
    batches = [d for d in RET.iterdir() if d.is_dir() and not d.name.startswith("_")] if RET.exists() else []
    for b in batches + [Path(x) for x in a.extra_local]:
        for f in b.rglob("*"):
            if f.is_file():
                local[str(f.relative_to(b))].append(f)
    rows = []
    for line in open(a.inventory):
        p = line.rstrip("\n").split("\t")
        if len(p) == 4:
            rows.append((p[0], int(p[1]), int(p[2]), p[3]))
    last = {}   # (folder, stem) -> highest epoch number of the cumulative per-epoch logs
    for rel, size, _, _ in rows:
        m = re.fullmatch(r"(.*)/(train_log|training_diagnostics)_(\d+)\.(csv|json)", rel)
        if m: last[(m.group(1), m.group(2))] = max(last.get((m.group(1), m.group(2)), -1), int(m.group(3)))
    def is_last(rel):
        m = re.fullmatch(r"(.*)/(train_log|training_diagnostics)_(\d+)\.(csv|json)", rel)
        return bool(m) and last[(m.group(1), m.group(2))] == int(m.group(3))

    def have(rel, size, h):
        cands = list(local.get(rel, []))
        if rel.startswith("artifacts/") and (WS / rel).is_file(): cands.append(WS / rel)
        if rel.startswith("RL_pricing_modified/platform/") and (WS / rel).is_file(): cands.append(WS / rel)
        ok = [c for c in cands if c.stat().st_size == size]
        if not cands: return "missing"
        if not ok: return "size differs"
        if h not in ("-", "DIR") and not any(sha(c) == h for c in ok): return "sha differs"
        return "local"
    cat_tot = collections.defaultdict(lambda: [0, 0, 0, 0])   # n, bytes, wanted_n, missing_n
    per_run = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    miss, bad = [], []
    for rel, size, mt, h in rows:
        cat = classify(rel, size)
        if cat == "log_epoch": cat = "log" if is_last(rel) else "log_intermediate"
        w = wanted(rel, size, cat)
        st = have(rel, size, h) if w else "-"
        t = cat_tot[cat]; t[0] += 1; t[1] += size
        if w:
            t[2] += 1
            if st != "local": t[3] += 1; miss.append((rel, size, cat, st))
            if st in ("size differs", "sha differs"): bad.append((rel, st))
        per_run[tag(rel)][cat][0] += 1; per_run[tag(rel)][cat][1] += size
        if st != "local" and w: per_run[tag(rel)][cat + ":MISSING"][0] += 1; per_run[tag(rel)][cat + ":MISSING"][1] += size
    (out / "retrieve_list.txt").write_text("".join(m[0] + "\n" for m in miss))
    tot = sum(m[1] for m in miss)
    (out / "retrieve_size.txt").write_text("{} files {} bytes ({:.3f} GB)\n".format(len(miss), tot, tot / 1e9))
    L = ["# 平台盘点与本机比对（第二十轮）", "", "盘点文件 `%s`，%d 行；本机比对根：`artifacts/platform_retrieved/*`（批次目录名不计入路径）和工作区 `artifacts/`。" % (a.inventory, len(rows)), "",
         "## 类别汇总（平台）", "", "| 类别 | 文件数 | 大小 GB | 需取回 | 其中本机缺 |", "|---|---|---|---|---|"]
    for c, t in sorted(cat_tot.items(), key=lambda kv: -kv[1][1]):
        L.append("| %s | %d | %.2f | %d | %d |" % (c, t[0], t[1] / 1e9, t[2], t[3]))
    L += ["", "取回集合（需要且本机缺）：**%d 个文件，%.3f GB**%s" % (len(miss), tot / 1e9, "；超过 5 GB，先停下说明" if tot > 5e9 else ""), "",
          "## 每个运行 / 区域（只列有完整检查点、轻量检查点、策略权重或缺文件的）", "", "| 运行 | 完整检查点 | 轻量检查点 | policy | weights | CRN | log | 缺失（需取回） |", "|---|---|---|---|---|---|---|---|"]
    for r, d in sorted(per_run.items()):
        mis = {k.split(":")[0]: v[0] for k, v in d.items() if k.endswith(":MISSING")}
        if not (d.get("ckpt_full") or d.get("ckpt_light") or d.get("policy") or d.get("weights") or mis): continue
        f = lambda k: "%d (%.1f GB)" % (d[k][0], d[k][1] / 1e9) if d.get(k) else "-"
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (r, f("ckpt_full"), f("ckpt_light"), f("policy"), f("weights"), f("crn"), f("log"), ", ".join("%s %d" % kv for kv in sorted(mis.items())) or "-"))
    L += ["", "## 只在平台上有的文件（需取回，按类别）", ""]
    bycat = collections.defaultdict(list)
    for m in miss: bycat[m[2]].append(m)
    for c, ms in sorted(bycat.items()):
        L += ["### %s（%d 个，%.3f GB）" % (c, len(ms), sum(m[1] for m in ms) / 1e9), ""] + ["- `%s`  %.1f MB  [%s]" % (m[0], m[1] / 1e6, m[3]) for m in sorted(ms)[:60]] + (["- …共 %d 个，其余见 retrieve_list.txt" % len(ms)] if len(ms) > 60 else []) + [""]
    L += ["## 完整检查点（不取回；抽权重后才可删）", ""] + ["- `%s`  %.2f GB" % (r, s / 1e9) for r, s, _, _ in rows if classify(r, s) == "ckpt_full"][:200]
    L += ["", "## timing_archive", ""]
    ta = [(r, s) for r, s, _, _ in rows if r.startswith("timing_archive/")]
    L.append("共 %d 个文件，%.2f GB；其中需取回 %d 个（%.3f GB）。" % (len(ta), sum(s for _, s in ta) / 1e9, sum(1 for m in miss if m[0].startswith("timing_archive/")), sum(m[1] for m in miss if m[0].startswith("timing_archive/")) / 1e9))
    if bad: L += ["", "## 大小或 sha 不一致", ""] + ["- `%s` %s" % b for b in bad]
    (out / "inventory_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:25])); print("wrote", out)


if __name__ == "__main__":
    main()
