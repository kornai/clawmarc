#!/usr/bin/env bash
# Same-topic MLDR-en sweep: 8 topic subsets x 7 models, plain fixed chunking, mean_tokw only.
# Plan: Blackboard/CLAUDE_mldr_topic_subsets_plan_20261212.md
#
#   scripts/topic_subsets/sweep_topics.sh samples    # fix the topic samples (scripts/topic_subsets/topic_samples.py)
#   scripts/topic_subsets/sweep_topics.sh mint       # embed and sign every card (keeps chunk vectors and full text)
#   scripts/topic_subsets/sweep_topics.sh reduce     # add `first` (truncation) on the 8k chunkers
#   scripts/topic_subsets/sweep_topics.sh eval       # dense + BM25/TF-IDF evaluation of every run, then labels.tsv
#   scripts/topic_subsets/sweep_topics.sh controls   # random-distractor controls (scripts/topic_subsets/topic_controls.py)
#   scripts/topic_subsets/sweep_topics.sh all        # all five in order
#
# Every phase skips work that is already done, so it can be rerun after an interruption;
# an interrupted mint run is resumed from its last checkpoint.
# Restrict with MODELS="bge e5" DATASETS="science technology" (space-separated).
#
# Settings that decide the vectors (chunker specs, precision, batch sizes, seed) are the same as in
# scripts/chunking_sweep/sweep_chunking.sh, so the topic runs' outputs carry the same labels as the chunking sweep's
# mldr-en runs; the controls take their random distractors from those runs.
set -euo pipefail

cd "$(dirname "$0")/../.."
PY=${MINTKIT_PYTHON:-myenv/bin/python}
SWEEP=${SWEEP_DIR:-cards/topics_mldr_en_20261212}
REFERENCE=${REFERENCE_SWEEP:-cards/sweep_chunking_20261208}   # its mldr-en runs give the control distractors
DEVICE=${DEVICE:-cuda}
SEED=20260910            # mint seed, as in the chunking sweep
SAMPLE_SEED=20261212     # topic sample draw

BATCH_SHORT=${BATCH_SHORT:-32}   # chunks of <= 512 tokens
BATCH_LONG=${BATCH_LONG:-2}      # chunks of ~8k tokens
PRECISION_LONG=${PRECISION_LONG:-bf16}

ALL_MODELS="mpnet bge mbert e5 bge-m3 jina-v3 qwen3"      # cheapest first
ALL_DATASETS="geo-settlements geo-countries people-leaders people-musicians history-modern everyday-life technology science"
MODELS=${MODELS:-$ALL_MODELS}
DATASETS=${DATASETS:-$ALL_DATASETS}

REDUCTIONS="mean_tokw"

# Each entry: GROUP|BATCH|chunker specs. One mint run per (topic, model, group).
# Only the no-overlap fixed chunker of each group in scripts/chunking_sweep/sweep_chunking.sh.
declare -A PLAN
PLAN[mpnet]="w128|$BATCH_SHORT|fixed:126"
PLAN[bge]="w512|$BATCH_SHORT|fixed:510"
PLAN[mbert]="w512|$BATCH_SHORT|fixed:510"
PLAN[e5]="w512|$BATCH_SHORT|fixed:508"
PLAN[bge-m3]="c512|$BATCH_SHORT|fixed:512;c8k|$BATCH_LONG|fixed:8190"
PLAN[jina-v3]="c512|$BATCH_SHORT|fixed:512;c8k|$BATCH_LONG|fixed:8192"
PLAN[qwen3]="c512|$BATCH_SHORT|fixed:512;c8k|$BATCH_LONG|fixed:8192"

# Truncation baseline: `first` on the 8k fixed chunker, from the cached chunk vectors.
declare -A TRUNCATE=([bge-m3]="fixed:8190" [jina-v3]="fixed:8192" [qwen3]="fixed:8192")

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$SWEEP/logs/sweep.log" >&2; }

source_args() {  # topic -> mint source and sample options
  echo "mldr:en --split test+dev --sample ids:$SWEEP/samples/$1/ids.txt"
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
  log "samples: $DATASETS"
  # shellcheck disable=SC2086
  "$PY" scripts/topic_subsets/topic_samples.py "$SWEEP/samples" --size 2000 --seed "$SAMPLE_SEED" --topics $DATASETS
}

phase_mint() {
  local model dataset entry group batch chunkers parent state dir extra precision
  for model in $MODELS; do
    IFS=';' read -ra entries <<< "${PLAN[$model]}"
    extra=()
    [[ $model == jina-v3 ]] && extra+=(--allow-remote-code)
    for dataset in $DATASETS; do
      [[ -f $SWEEP/samples/$dataset/ids.txt ]] || { log "FAILED mint $dataset: no sample (run the samples phase)"; continue; }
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
        precision=auto
        [[ $group == c8k ]] && precision=$PRECISION_LONG
        log "mint   $dataset $model $group: $chunkers | $REDUCTIONS | precision $precision"
        # shellcheck disable=SC2046
        "$PY" -m mintkit mint $(source_args "$dataset") --seed "$SEED" \
          --models "$model" "${extra[@]}" --device "$DEVICE" \
          --chunkers $chunkers --reductions $REDUCTIONS \
          --batch-chunks "$batch" --precision "$precision" --keep-chunk-vectors --keep-full-text \
          --runs-dir "$parent" 2>&1 | tee -a "$SWEEP/logs/$dataset.$model.$group.log" \
          || log "FAILED mint $dataset $model $group (see logs/$dataset.$model.$group.log)"
      done
    done
  done
}

phase_reduce() {
  local dataset model group dir spec
  while read -r dataset model group dir; do
    [[ $group == c8k ]] || continue
    spec=${TRUNCATE[$model]}
    if find "$dir/vectors/$model" -mindepth 2 -maxdepth 2 -type d -name 'first-*' | grep -q .; then
      log "skip   reduce $dataset $model $group (first exists)"
      continue
    fi
    log "reduce $dataset $model $group $spec: first (truncation)"
    "$PY" -m mintkit reduce "$dir" --reductions first --chunker "$spec" \
      || log "FAILED reduce $dataset $model $group $spec"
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

phase_controls() {
  log "controls: $DATASETS | $MODELS"
  # shellcheck disable=SC2086
  complete_runs | "$PY" scripts/topic_subsets/topic_controls.py --sweep "$SWEEP" --reference "$REFERENCE" \
    2>&1 | tee -a "$SWEEP/logs/controls.log" || log "FAILED controls (see logs/controls.log)"
}

write_labels() {  # labels.tsv: every card set's output label -> dataset, model, chunker spec, reduction spec
  complete_runs | "$PY" -c '
import json, sys
print("dataset\tmodel\tgroup\trun_id\tlabel\tchunker\treduction\tsigned_cards")
for line in sys.stdin:
    dataset, model, group, run_dir = line.split()
    run = json.load(open(f"{run_dir}/manifest.json"))
    for label, out in run["outputs"][model]["reductions"].items():
        chunker = out.get("chunker_spec") or "default (fixed:<model window>)"
        red = {k: v for k, v in out["reduction"].items() if k not in ("name", "version")}
        red = out["reduction"]["name"] + (":" + ",".join(f"{k}={v}" for k, v in red.items()) if red else "")
        run_id, cards = run["run_id"], out["cards"]
        print(f"{dataset}\t{model}\t{group}\t{run_id}\t{label}\t{chunker}\t{red}\t{cards}")
' > "$SWEEP/labels.tsv"
  log "wrote $SWEEP/labels.tsv ($(($(wc -l < "$SWEEP/labels.tsv") - 1)) card sets)"
}

mkdir -p "$SWEEP/logs"
case ${1:-} in
  samples)  phase_samples ;;
  mint)     phase_mint ;;
  reduce)   phase_reduce ;;
  eval)     phase_eval ;;
  controls) phase_controls ;;
  all)      phase_samples; phase_mint; phase_reduce; phase_eval; phase_controls ;;
  *) sed -n '2,18p' "$0"; exit 2 ;;
esac
