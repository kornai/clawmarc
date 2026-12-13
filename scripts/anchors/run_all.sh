#!/usr/bin/env bash
# Anchor experiment, end to end after anchor_data.py: for each model, wait until its training-article
# run is minted and its train queries are encoded (scripts/anchors/mint_train.sh, run separately),
# then run the grid (run_anchors.py) and refresh the summary and plot (summarize.py).
#
#   scripts/anchors/run_all.sh            # MODELS="e5 bge" to restrict
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${MINTKIT_PYTHON:-myenv/bin/python}
OUT=cards/anchors_20261213
MODELS=${MODELS:-"bge e5 bge-m3 jina-v3 qwen3"}
declare -A GROUP=([bge]=w512 [e5]=w512 [bge-m3]=c512 [jina-v3]=c512 [qwen3]=c512)

for model in $MODELS; do
  until compgen -G "$OUT/runs/train/$model/${GROUP[$model]}/*/queries/$model.f32.npy" > /dev/null; do
    sleep 120
  done
  echo "$(date -u +%FT%TZ) grid $model" | tee -a "$OUT/logs/run_all.log"
  "$PY" scripts/anchors/run_anchors.py --models "$model" 2>&1 | tee -a "$OUT/logs/run_all.log" \
    || echo "$(date -u +%FT%TZ) FAILED grid $model" | tee -a "$OUT/logs/run_all.log"
  "$PY" scripts/anchors/summarize.py > "$OUT/logs/summary.txt" 2>&1 || true
done
echo "$(date -u +%FT%TZ) all done" | tee -a "$OUT/logs/run_all.log"
