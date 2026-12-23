#!/usr/bin/env bash
# Experiment 3 (target-corpus adaptation): fine-tune all 5 architectures on each of the 5 target
# corpus subsets from the public pretrained models (25 runs), fixed budget of 4,000 steps, final
# weights (Whisper: --no_selection; the CTC script never selects a checkpoint), then decode
# every test set with run_track_b_eval.py.
# Resumable: skips any (corpus, architecture) whose runs/track_b/<corpus>/<arch>/DONE marker exists.
# Requires bash >= 4 (associative arrays).
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-.venv/bin/python}
RUNS=runs/track_b
LOGS=logs/track_b
mkdir -p "$RUNS" "$LOGS"

declare -A CORPORA=(
  [xbmu_amdo31]="data/xbmu_amdo31/processed"
  [tibmd_amdo]="data/tibmd_muc/processed/amdo"
  [tibmd_kham]="data/tibmd_muc/processed/kham"
  [tibmd_utsang_lhasa]="data/tibmd_muc/processed/utsang_lhasa"
  [tibmd_utsang_shigatse]="data/tibmd_muc/processed/utsang_shigatse"
)

run_one() {
  local corpus="$1" arch_label="$2" out="$3"; shift 3
  local marker="$out/DONE"
  if [ -f "$marker" ]; then
    echo "[skip] $corpus/$arch_label already done"
    return 0
  fi
  mkdir -p "$out"
  echo "[start] $corpus/$arch_label -> $out  $(date)"
  if "$@" > "$LOGS/${corpus}_${arch_label}.log" 2>&1; then
    touch "$marker"
    echo "[done]  $corpus/$arch_label  $(date)"
  else
    echo "[FAIL]  $corpus/$arch_label  $(date) -- see $LOGS/${corpus}_${arch_label}.log"
  fi
}

# Smallest corpus first, to surface pipeline problems quickly before the large runs.
# MUC Shigatse last: only 4 speakers in total (3 train / 1 test).
ORDER=(tibmd_kham xbmu_amdo31 tibmd_amdo tibmd_utsang_lhasa tibmd_utsang_shigatse)

for corpus in "${ORDER[@]}"; do
  ds="${CORPORA[$corpus]}"

  for size in tiny base small; do
    run_one "$corpus" "whisper_$size" "$RUNS/$corpus/whisper_$size" \
      "$PY" scripts/train/finetune_whisper.py --dataset_path "$ds" --model_size "$size" \
      --no_selection --output_dir "$RUNS/$corpus/whisper_$size"
  done

  run_one "$corpus" wav2vec2_base "$RUNS/$corpus/wav2vec2_base" \
    "$PY" scripts/train/finetune_ctc.py --dataset_path "$ds" --backbone wav2vec2 \
    --output_dir "$RUNS/$corpus/wav2vec2_base"

  run_one "$corpus" hubert_base "$RUNS/$corpus/hubert_base" \
    "$PY" scripts/train/finetune_ctc.py --dataset_path "$ds" --backbone hubert \
    --output_dir "$RUNS/$corpus/hubert_base"
done

echo "=== Experiment 3 training complete $(date); decoding test sets"
"$PY" scripts/eval/run_track_b_eval.py 2>&1 | tee "$LOGS/eval_track_b.log"
