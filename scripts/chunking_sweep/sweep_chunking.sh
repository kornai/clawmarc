#!/usr/bin/env bash
# Chunking x reduction sweep: 7 models x 5 collections, cards first, evaluation after.
#
#   scripts/chunking_sweep/sweep_chunking.sh samples   # fix the document samples (MLDR en/de/ar, AK's RCV1 5000)
#   scripts/chunking_sweep/sweep_chunking.sh mint      # embed and sign every card (keeps chunk vectors and full text)
#   scripts/chunking_sweep/sweep_chunking.sh reduce    # add mean_tokw:weights=new (overlapping chunkers) and first (truncation)
#   scripts/chunking_sweep/sweep_chunking.sh eval      # dense + BM25/TF-IDF evaluation of every run
#   scripts/chunking_sweep/sweep_chunking.sh all       # all four in order
#
# Every phase skips work that is already done, so it can be rerun after an interruption;
# an interrupted mint run is resumed from its last checkpoint.
# Restrict with MODELS="bge e5" DATASETS="cranfield mldr-en" (space-separated).
set -euo pipefail

cd "$(dirname "$0")/../.."
PY=${MINTKIT_PYTHON:-myenv/bin/python}
SWEEP=${SWEEP_DIR:-cards/sweep_chunking_20261208}
DEVICE=${DEVICE:-cuda}
SEED=20260910
RCV1_TGZ=${RCV1_TGZ:-/home/kornai/newreuters.tgz}
RCV1_DIR=${RCV1_DIR:-data/newreuters/NewReuters}
CRANFIELD=${CRANFIELD:-/home/vincesz/data/cranfield}

# Embedding batch size, in chunks (mintkit batches by chunk count, not tokens).
BATCH_SHORT=${BATCH_SHORT:-32}   # chunks of <= 512 tokens
BATCH_LONG=${BATCH_LONG:-2}      # chunks of ~8k tokens
PRECISION_LONG=${PRECISION_LONG:-bf16}   # 8k runs: fp32 attention over 8k tokens took ~11 min per window

ALL_MODELS="mpnet bge mbert e5 bge-m3 jina-v3 qwen3"      # cheapest first; jina-v4 left out
ALL_DATASETS="cranfield newreuters mldr-en mldr-de mldr-ar"
MODELS=${MODELS:-$ALL_MODELS}
DATASETS=${DATASETS:-$ALL_DATASETS}

REDUCTIONS="mean_tokw mean max head ema"

# Chunk budgets are body tokens. The nominal 128/512/8192 are cut to what each model can take
# after its special tokens and document prefix (mpnet 126, bge/mbert 510, e5 508, bge-m3 8190);
# mint refuses a chunker larger than that.
# Each entry: GROUP|BATCH|chunker specs. One mint run per (dataset, model, group).
declare -A PLAN
PLAN[mpnet]="w128|$BATCH_SHORT|fixed:126 fixed:126,overlap=32 sent:126 sent:126,overlap=1"
PLAN[bge]="w512|$BATCH_SHORT|fixed:510 fixed:510,overlap=64 sent:510 sent:510,overlap=2 para:510 para:510,overlap=1"
PLAN[mbert]="w512|$BATCH_SHORT|fixed:510 fixed:510,overlap=64 sent:510 sent:510,overlap=2 para:510 para:510,overlap=1"
PLAN[e5]="w512|$BATCH_SHORT|fixed:508 fixed:508,overlap=64 sent:508 sent:508,overlap=2 para:508 para:508,overlap=1"
C512="fixed:512 fixed:512,overlap=64 sent:512 sent:512,overlap=2 para:512 para:512,overlap=1"
# 8k: fixed only. Most documents are shorter than 8k tokens, so sent/para would mostly repeat the same
# single chunk (dropped 2026-12-09 to cut the runtime).
c8k() { echo "fixed:$1 fixed:$1,overlap=256"; }
PLAN[bge-m3]="c512|$BATCH_SHORT|$C512;c8k|$BATCH_LONG|$(c8k 8190)"
PLAN[jina-v3]="c512|$BATCH_SHORT|$C512;c8k|$BATCH_LONG|$(c8k 8192)"
PLAN[qwen3]="c512|$BATCH_SHORT|$C512;c8k|$BATCH_LONG|$(c8k 8192)"

# Truncation ("one chunk, the rest of the document cut"): the `first` reduction on a fixed chunker
# of at most 8192 tokens, taken from each model's 8k fixed chunker (bge-m3 8190, its window; jina-v3
# and qwen3 8192, so qwen3 is cut at 8192 too, not at its 32k window).
declare -A TRUNCATE=([bge-m3]="fixed:8190" [jina-v3]="fixed:8192" [qwen3]="fixed:8192")

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$SWEEP/logs/sweep.log" >&2; }

source_args() {  # dataset -> mint source and sample options
  case $1 in
    cranfield)  echo "cranfield:$CRANFIELD --split test" ;;
    newreuters) echo "newreuters:$RCV1_DIR --split topics --sample ids:$SWEEP/samples/newreuters/ids.txt" ;;
    mldr-*)     echo "mldr:${1#mldr-} --split test --sample ids:$SWEEP/samples/$1/ids.txt" ;;
  esac
}

run_status() {  # run parent dir -> "complete DIR", "partial DIR" or "none"
  local manifest
  [[ -d $1 ]] || { echo none; return; }
  manifest=$(find "$1" -mindepth 2 -maxdepth 2 -name manifest.json 2>/dev/null | sort | tail -n 1)
  [[ -z $manifest ]] && { echo none; return; }
  "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$manifest" | tr -d '\n'
  echo " $(dirname "$manifest")"
}

complete_runs() {  # yields "dataset model group run_dir" for every finished run
  local dataset model entry group parent state dir
  for model in $MODELS; do
    IFS=';' read -ra entries <<< "${PLAN[$model]}"
    for dataset in $DATASETS; do
      for entry in "${entries[@]}"; do
        group=${entry%%|*}
        parent="$SWEEP/runs/$dataset/$model/$group"
        read -r state dir <<< "$(run_status "$parent")"
        [[ $state == complete ]] && echo "$dataset $model $group $dir"
      done
    done
  done
}

phase_samples() {
  if [[ " $DATASETS " == *" newreuters "* && ! -d $RCV1_DIR ]]; then
    log "unpacking $RCV1_TGZ into $(dirname "$RCV1_DIR")"
    mkdir -p "$(dirname "$RCV1_DIR")"
    tar xzf "$RCV1_TGZ" -C "$(dirname "$RCV1_DIR")"
  fi
  if [[ -d $RCV1_DIR && ! -f $RCV1_DIR/topic_codes.txt ]]; then
    unzip -o -j "$RCV1_DIR/codes.zip" topic_codes.txt -d "$RCV1_DIR"   # query texts for the topics split
  fi
  local langs=() reuters=()
  for dataset in $DATASETS; do
    case $dataset in
      mldr-en) langs+=(en:4000) ;;
      mldr-de) langs+=(de:2000) ;;
      mldr-ar) langs+=(ar:2000) ;;
      newreuters) reuters=(--reuters "$RCV1_DIR") ;;
    esac
  done
  log "samples: ${langs[*]} ${reuters[*]}"
  "$PY" scripts/chunking_sweep/sweep_samples.py "$SWEEP/samples" --mldr "${langs[@]}" --mldr-split test --seed "$SEED" "${reuters[@]}"
}

phase_mint() {
  local model dataset entry group batch chunkers parent state dir reductions extra
  for model in $MODELS; do
    IFS=';' read -ra entries <<< "${PLAN[$model]}"
    extra=()
    [[ $model == jina-v3 ]] && extra+=(--allow-remote-code)
    for dataset in $DATASETS; do
      for entry in "${entries[@]}"; do
        IFS='|' read -r group batch chunkers <<< "$entry"
        parent="$SWEEP/runs/$dataset/$model/$group"
        read -r state dir <<< "$(run_status "$parent")"
        if [[ $state == complete ]]; then
          log "skip   $dataset $model $group (complete: $dir)"
          continue
        fi
        mkdir -p "$parent"
        if [[ $state == partial ]]; then
          log "resume $dataset $model $group ($dir)"
          "$PY" -m mintkit mint --resume "$dir" 2>&1 | tee -a "$SWEEP/logs/$dataset.$model.$group.log" \
            || log "FAILED resume $dataset $model $group (see logs/$dataset.$model.$group.log)"
          continue
        fi
        reductions=$REDUCTIONS
        precision=auto   # mintkit: fp16 on CUDA for models checked against fp32, else fp32
        [[ $group == c8k ]] && precision=$PRECISION_LONG
        log "mint   $dataset $model $group: $chunkers | $reductions | precision $precision"
        # shellcheck disable=SC2046
        "$PY" -m mintkit mint $(source_args "$dataset") --seed "$SEED" \
          --models "$model" "${extra[@]}" --device "$DEVICE" \
          --chunkers $chunkers --reductions $reductions \
          --batch-chunks "$batch" --precision "$precision" --keep-chunk-vectors --keep-full-text \
          --runs-dir "$parent" 2>&1 | tee -a "$SWEEP/logs/$dataset.$model.$group.log" \
          || log "FAILED mint $dataset $model $group (see logs/$dataset.$model.$group.log)"
      done
    done
  done
}

phase_reduce() {
  local dataset model group dir entry chunkers spec
  while read -r dataset model group dir; do
    IFS=';' read -ra entries <<< "${PLAN[$model]}"
    for entry in "${entries[@]}"; do
      [[ ${entry%%|*} == "$group" ]] || continue
      chunkers=${entry##*|}
      for spec in $chunkers; do
        if [[ $spec == *overlap=* ]]; then
          log "reduce $dataset $model $group $spec: mean_tokw:weights=new"
          "$PY" -m mintkit reduce "$dir" --reductions mean_tokw:weights=new --chunker "$spec" \
            || log "FAILED reduce $dataset $model $group $spec"
        fi
        if [[ ${TRUNCATE[$model]:-} == "$spec" ]]; then
          log "reduce $dataset $model $group $spec: first (truncation)"
          "$PY" -m mintkit reduce "$dir" --reductions first --chunker "$spec" \
            || log "FAILED reduce $dataset $model $group $spec"
        fi
      done
    done
  done < <(complete_runs)
}

phase_eval() {
  local dataset model group dir extra
  while read -r dataset model group dir; do
    if [[ -d $dir/eval && -z ${FORCE_EVAL:-} ]]; then   # FORCE_EVAL=1 re-evaluates (e.g. after new reductions)
      log "skip   eval $dataset $model $group (already evaluated)"
      continue
    fi
    extra=()
    [[ $model == jina-v3 ]] && extra+=(--allow-remote-code)
    log "eval   $dataset $model $group"
    "$PY" -m mintkit eval "$dir" --backends numpy --k 10 100 --device "$DEVICE" "${extra[@]}" \
      --lexical-cache "$SWEEP/.lexical" --output "$SWEEP/retrieval.csv" \
      2>&1 | tee -a "$SWEEP/logs/$dataset.$model.$group.eval.log" \
      || log "FAILED eval $dataset $model $group"
  done < <(complete_runs)
  write_labels
}

write_labels() {  # labels.tsv: every card set's output label -> dataset, model, chunker spec, reduction spec
  complete_runs | "$PY" -c '
import json, sys
print("dataset\tmodel\tgroup\trun_id\tlabel\tchunker\treduction\tsigned_cards")
for line in sys.stdin:
    dataset, model, group, run_dir = line.split()
    run = json.load(open(f"{run_dir}/manifest.json"))
    for label, out in run["outputs"][model]["reductions"].items():
        # A label without a chunker prefix is mintkit default chunker: fixed at the model window, no overlap.
        chunker = out.get("chunker_spec") or "default (fixed:<model window>)"
        red = {k: v for k, v in out["reduction"].items() if k not in ("name", "version")}
        red = out["reduction"]["name"] + (":" + ",".join(f"{k}={v}" for k, v in red.items()) if red else "")
        run_id, cards = run["run_id"], out["cards"]  # 0 for models without a card profile (vectors only)
        print(f"{dataset}\t{model}\t{group}\t{run_id}\t{label}\t{chunker}\t{red}\t{cards}")
' > "$SWEEP/labels.tsv"
  log "wrote $SWEEP/labels.tsv ($(($(wc -l < "$SWEEP/labels.tsv") - 1)) card sets)"
}

mkdir -p "$SWEEP/logs"
case ${1:-} in
  samples) phase_samples ;;
  mint)    phase_mint ;;
  reduce)  phase_reduce ;;
  eval)    phase_eval ;;
  all)     phase_samples; phase_mint; phase_reduce; phase_eval ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
