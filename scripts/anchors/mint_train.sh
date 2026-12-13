#!/usr/bin/env bash
# Embed the MLDR-en training articles for the anchor experiment (training only, never indexed).
#
#   scripts/anchors/mint_train.sh
#
# Documents: cards/anchors_20261213/sets/embed_ids.txt (written by anchor_data.py): the 7,363 train
# positives that are not in the MLDR-en corpus (text from train.jsonl.gz, positives mode) plus the
# 255 train positives already embedded elsewhere, so that one run carries the queries of all 7,618
# usable train queries. Settings match the chunking sweep exactly (fixed chunker at 512 tokens:
# bge 510, e5 508, others 512; no overlap; mean_tokw; precision auto; seed 20260910). `eval` then
# encodes the train queries (queries/<model>.f32.npy) and scores them against the train articles.
#
# Waits for the GPU to have at least MIN_FREE_MB free before each model, because the GPU is shared.
# Restrict with MODELS="bge e5". Reruns skip complete runs and resume partial ones.
set -euo pipefail

cd "$(dirname "$0")/../.."
PY=${MINTKIT_PYTHON:-myenv/bin/python}
OUT=${OUT:-cards/anchors_20261213}
IDS=$OUT/sets/embed_ids.txt
MODELS=${MODELS:-"bge e5 bge-m3 jina-v3 qwen3"}
MIN_FREE_MB=${MIN_FREE_MB:-10000}
SEED=20260910

declare -A GROUP=([bge]=w512 [e5]=w512 [bge-m3]=c512 [jina-v3]=c512 [qwen3]=c512)
declare -A CHUNKER=([bge]=fixed:510 [e5]=fixed:508 [bge-m3]=fixed:512 [jina-v3]=fixed:512 [qwen3]=fixed:512)

mkdir -p "$OUT/logs"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$OUT/logs/mint_train.log" >&2; }

wait_gpu() {
  local free
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( free >= MIN_FREE_MB )) && return
    log "waiting for GPU: ${free} MiB free, need ${MIN_FREE_MB}"
    sleep 300
  done
}

status() {  # group dir -> "complete DIR" | "partial DIR" | "none"
  local manifest
  manifest=$(find "$1" -mindepth 2 -maxdepth 2 -name manifest.json 2>/dev/null | sort | tail -n 1)
  [[ -z $manifest ]] && { echo none; return; }
  echo "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$manifest") $(dirname "$manifest")"
}

[[ -f $IDS ]] || { log "missing $IDS: run scripts/anchors/anchor_data.py $OUT first"; exit 1; }
for model in $MODELS; do
  parent=$OUT/runs/train/$model/${GROUP[$model]}
  mkdir -p "$parent"
  extra=()
  [[ $model == jina-v3 ]] && extra+=(--allow-remote-code)
  read -r state dir <<< "$(status "$parent")"
  if [[ $state != complete ]]; then
    wait_gpu
    if [[ $state == partial ]]; then
      log "resume $model ($dir)"
      "$PY" -m mintkit mint --resume "$dir" >> "$OUT/logs/train.$model.log" 2>&1 || { log "FAILED resume $model"; continue; }
    else
      log "mint   $model ${CHUNKER[$model]} mean_tokw"
      "$PY" -m mintkit mint mldr:en --split train --mode positives --sample "ids:$IDS" --seed "$SEED" \
        --models "$model" "${extra[@]}" --device cuda --chunkers "${CHUNKER[$model]}" --reductions mean_tokw \
        --batch-chunks 32 --precision auto --runs-dir "$parent" >> "$OUT/logs/train.$model.log" 2>&1 \
        || { log "FAILED mint $model (see logs/train.$model.log)"; continue; }
    fi
    read -r state dir <<< "$(status "$parent")"
  fi
  if [[ ! -f $dir/queries/$model.f32.npy ]]; then
    wait_gpu
    log "eval   $model (encodes the train queries)"
    "$PY" -m mintkit eval "$dir" --backends numpy --k 10 100 --device cuda "${extra[@]}" --no-lexical \
      --output "$OUT/train_runs_retrieval.csv" >> "$OUT/logs/train.$model.eval.log" 2>&1 \
      || log "FAILED eval $model"
  fi
  log "done   $model ($dir)"
done
