#!/bin/bash
# Run on Moderina (this checkout).  Builds the upload set under <WORK>/tmp/upload/{A,B}, prints sizes and sha256; uploads NOTHING.
#   A = code + small data (about 20 MB):  enough for check_env and the grid timing jobs
#   B = NYC data (about 9 GB):            only after you confirm the data boundary (FIRST_RUN.md section 2)
# Never included: data_external/ (D1), artifacts/nyc_driver_params/csv, results/, checkpoints, .venv, RL文档数据库.
set -euo pipefail
WORK=/home/hustar/Projects/RL_Pricing
cd "$WORK/RL_pricing_modified"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "tracked files are modified: commit first (the archive is made from HEAD)"; exit 1; }
git rev-parse HEAD > /dev/null
U="$WORK/tmp/upload"; rm -rf "$U"; mkdir -p "$U/A/artifacts/nyc_driver_params" "$U/A/artifacts/v2_runs/r10/static_B" "$U/A/artifacts/v2_runs/r10/proto2" "$U/A/scenarios" "$U/B"
git rev-parse HEAD > "$U/COMMIT"
git archive --format=tar.gz --prefix=RL_pricing_modified/ HEAD -o "$U/A/rlp_code.tar.gz"          # tracked files only (no .git, no results)
cp "$U/COMMIT" "$U/A/COMMIT"
cp "$WORK/artifacts/nyc_driver_params/driver_params_nyc.json" "$U/A/artifacts/nyc_driver_params/"   # approved by you 2026-12-14 (own use, no redistribution)
cp "$WORK"/artifacts/v2_runs/r10/static_B/*_start_*.json "$U/A/artifacts/v2_runs/r10/static_B/"   # every cell present now (S1_M2 for the timing job; the rest are used by the later T3 reruns)
cp "$WORK"/artifacts/v2_runs/r10/proto2/*_start_*.json "$U/A/artifacts/v2_runs/r10/proto2/" 2>/dev/null || echo "WARN: no protocol-v2 start files yet (run r10_proto_all first)"
mkdir -p "$U/A/artifacts/v2_runs/r20/src" "$U/A/artifacts/v2_runs/r20/proto2"   # round 20: source cells of the decomposition and the start files of the theta_d 0.1 near scans
for c in S1_M2 S1r1_M2 S1r2_M2 S1r3_M2 S1r1_M2_q0.0 S1r2_M2_q0.0 S1r3_M2_q0.0; do cp "$WORK/artifacts/v2_runs/r10/proto2/$c.json" "$U/A/artifacts/v2_runs/r20/src/"; done
for r in 1 2 3; do cp "$WORK/artifacts/v2_runs/r10/proto2/S1r${r}t01_M2_start_P1.json" "$U/A/artifacts/v2_runs/r20/proto2/"; done
mkdir -p "$U/A/artifacts/v2_runs/r21/src" "$U/A/artifacts/v2_runs/r21/src_decomp"   # round 21: source cells of the (b) re-search and the round-20 B / C solutions
for c in S1_M2 S1r1_M2 S1r2_M2 S1r3_M2 S1r1_M2_q0.0 S1r2_M2_q0.0 S1r3_M2_q0.0; do cp "$WORK/artifacts/v2_runs/r10/proto2/$c.json" "$U/A/artifacts/v2_runs/r21/src/"; cp "$WORK/artifacts/v2_runs/r20/decomp/${c}_decomp.json" "$U/A/artifacts/v2_runs/r21/src_decomp/"; done
cp "$WORK/artifacts/v2_runs/r20/proto2/S1_M2_q0.0_kfix.json" "$U/A/artifacts/v2_runs/r21/src/"; cp "$WORK/artifacts/v2_runs/r20/decomp/S1_M2_q0.0_kfix_decomp.json" "$U/A/artifacts/v2_runs/r21/src_decomp/"
for q in 0.0 1.0; do cp "$WORK/artifacts/v2_runs/r20/proto2/S1_M2_q${q}_dk0.0_kfix.json" "$U/A/artifacts/v2_runs/r21/src/"; for r in 1 2 3; do cp "$WORK/artifacts/v2_runs/r20/proto2/S1r${r}_M2_q${q}_dk0.0.json" "$U/A/artifacts/v2_runs/r21/src/"; done; done
mkdir -p "$U/A/artifacts/v2_runs/r17/gate_start"; cp "$WORK"/artifacts/v2_runs/r17/gate_start/*.json "$U/A/artifacts/v2_runs/r17/gate_start/"   # round 17: resource-gate starts only (tools/r17_gate_start.py)
mkdir -p "$U/A/artifacts/v2_runs/t3_static"; cp "$WORK/artifacts/v2_runs/t3_static/nyc_sb30.json" "$WORK/artifacts/v2_runs/t3_static/nyc_orig30.json" "$U/A/artifacts/v2_runs/t3_static/"   # legacy NYC-30 optimum: centre of the NYC-242 search region
cp -r "$WORK/scenarios/supply_binding" "$WORK/scenarios/supply_binding_mid" "$WORK/scenarios/supply_binding_high" "$WORK/scenarios/supply_binding_s1" "$WORK/scenarios/supply_binding_s2" "$WORK/scenarios/supply_binding_s3" "$WORK/scenarios/supply_binding_f24" "$WORK/scenarios/supply_binding_f48" "$WORK/scenarios/supply_binding_m525" "$WORK/scenarios/supply_binding_m525_s1" "$WORK/scenarios/supply_binding_m525_s2" "$WORK/scenarios/supply_binding_m525_s3" "$WORK/scenarios/supply_binding_c05" "$WORK/scenarios/supply_binding_c05_s1" "$WORK/scenarios/supply_binding_c05_s2" "$WORK/scenarios/supply_binding_c05_s3" "$WORK/scenarios/supply_binding_c025" "$WORK/scenarios/supply_binding_c025_s1" "$WORK/scenarios/supply_binding_c025_s2" "$WORK/scenarios/supply_binding_c025_s3" "$WORK/scenarios/supply_binding_s1_f24" "$WORK/scenarios/supply_binding_s1_f48" "$WORK/scenarios/supply_binding_s2_f24" "$WORK/scenarios/supply_binding_s2_f48" "$WORK/scenarios/supply_binding_s3_f24" "$WORK/scenarios/supply_binding_s3_f48" "$U/A/scenarios/"   # S2 / S3 (round 11 T4)
for d in supply_binding supply_binding_mid supply_binding_high supply_binding_s1 supply_binding_s2 supply_binding_s3 supply_binding_f24 supply_binding_f48 supply_binding_m525 supply_binding_m525_s1 supply_binding_m525_s2 supply_binding_m525_s3 supply_binding_c05 supply_binding_c05_s1 supply_binding_c05_s2 supply_binding_c05_s3 supply_binding_c025 supply_binding_c025_s1 supply_binding_c025_s2 supply_binding_c025_s3 supply_binding_s1_f24 supply_binding_s1_f48 supply_binding_s2_f24 supply_binding_s2_f48 supply_binding_s3_f24 supply_binding_s3_f48; do   # fail now, not after 2 h of an empty job
  n=$(ls "$U/A/scenarios/$d"/*.npy 2>/dev/null | wc -l); [ "$n" -ge 7 ] || { echo "scenario $d incomplete in the upload ($n .npy files)"; exit 1; }
done
# B is NOT copied (9 GB, the disk is tight): it is uploaded from where it lives, the checksums are taken in place
( cd "$U/A" && find . -type f | sed 's#^\./##' | sort | xargs sha256sum > ../A.sha256 )
( cd "$WORK" && find RL_pricing_baseline/nyc_small scenarios/nyc_agg30 scenarios/nyc30_sb -type f | sort | xargs sha256sum > "$U/B.sha256" )
du -sh "$U/A"; ( cd "$WORK" && du -sh RL_pricing_baseline/nyc_small scenarios/nyc_agg30 scenarios/nyc30_sb ); echo "--- A.sha256"; cat "$U/A.sha256"; echo "--- B.sha256 (largest files)"; cat "$U/B.sha256"
