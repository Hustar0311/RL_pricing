#!/bin/bash
# Run on Moderina (this checkout).  Builds the upload set under <WORK>/tmp/upload/{A,B}, prints sizes and sha256; uploads NOTHING.
#   A = code + small data (about 20 MB):  enough for check_env and the grid timing jobs
#   B = NYC data (about 9 GB):            only after you confirm the data boundary (FIRST_RUN.md section 2)
# Never included: data_external/ (D1), artifacts/nyc_driver_params/csv, results/, checkpoints, .venv, RL文档数据库.
set -euo pipefail
WORK=/home/hustar/Documents/Projects/RL_Pricing
cd "$WORK/RL_pricing_modified"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "tracked files are modified: commit first (the archive is made from HEAD)"; exit 1; }
git rev-parse HEAD > /dev/null
U="$WORK/tmp/upload"; rm -rf "$U"; mkdir -p "$U/A/artifacts/nyc_driver_params" "$U/A/artifacts/v2_runs/r10/static_B" "$U/A/scenarios" "$U/B"
git rev-parse HEAD > "$U/COMMIT"
git archive --format=tar.gz --prefix=RL_pricing_modified/ HEAD -o "$U/A/rlp_code.tar.gz"          # tracked files only (no .git, no results)
cp "$U/COMMIT" "$U/A/COMMIT"
cp "$WORK/artifacts/nyc_driver_params/driver_params_nyc.json" "$U/A/artifacts/nyc_driver_params/"   # NEEDS YOUR CONFIRMATION (section 2)
cp "$WORK"/artifacts/v2_runs/r10/static_B/S1_M2_start_*.json "$U/A/artifacts/v2_runs/r10/static_B/"
cp -r "$WORK/scenarios/supply_binding" "$U/A/scenarios/"
# B is NOT copied (9 GB, the disk is tight): it is uploaded from where it lives, the checksums are taken in place
( cd "$U/A" && find . -type f | sed 's#^\./##' | sort | xargs sha256sum > ../A.sha256 )
( cd "$WORK" && find RL_pricing_baseline/nyc_small scenarios/nyc_agg30 scenarios/nyc30_sb -type f | sort | xargs sha256sum > "$U/B.sha256" )
du -sh "$U/A"; ( cd "$WORK" && du -sh RL_pricing_baseline/nyc_small scenarios/nyc_agg30 scenarios/nyc30_sb ); echo "--- A.sha256"; cat "$U/A.sha256"; echo "--- B.sha256 (largest files)"; cat "$U/B.sha256"
