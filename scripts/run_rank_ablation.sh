#!/usr/bin/env bash
# Experiment 4 (rank-by-data ablation), Whisper Small on NICT-Tib1 (billingsmoore/nict-tib1).
#   1. LoRA learning-rate sweep: r=8, alpha=16, all training data, LR in {1e-4, 3e-4, 1e-3},
#      with 10% of the 17 training speakers (2 speakers, seed 42) held out from training.
#      The LR with the lowest micro CER on those held-out speakers is used below; the test set
#      is not used. (The paper's sweep selected 1e-3.)
#   2. LoRA grid: rank r in {4,8,16,32} (alpha = 2r) x data fraction in {25,50,75,100}%.
#   3. Full fine-tuning at the same four data fractions (size-default LR 1.25e-5).
# Every run trains a fixed 4.24-epoch budget, so smaller fractions get proportionally fewer
# optimizer updates, and keeps its final weights (--no_selection).
# Resumable via DONE markers, same pattern as run_track_b.sh.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-.venv/bin/python}
DS="billingsmoore/nict-tib1"
RUNS=runs/rank_ablation
SWEEP_RUNS=runs/lora_lr_sweep
LOGS=logs/rank_ablation
mkdir -p "$RUNS" "$SWEEP_RUNS" "$LOGS" results

run_one() {
  local label="$1" out="$2"; shift 2
  local marker="$out/DONE"
  if [ -f "$marker" ]; then
    echo "[skip] $label already done"
    return 0
  fi
  mkdir -p "$out"
  echo "[start] $label -> $out  $(date)"
  if "$@" > "$LOGS/${label}.log" 2>&1; then
    touch "$marker"
    echo "[done]  $label  $(date)"
  else
    echo "[FAIL]  $label  $(date) -- see $LOGS/${label}.log"
  fi
}

# 1. LoRA learning-rate sweep on held-out training speakers
SWEEP=()
for lr in 1e-4 3e-4 1e-3; do
  out="$SWEEP_RUNS/r8_lr$lr"
  run_one "sweep_r8_lr$lr" "$out" \
    "$PY" scripts/train/finetune_whisper.py --dataset_path "$DS" --model_size small \
    --lora --lora_r 8 --lora_alpha 16 --epochs 4.24 --learning_rate "$lr" \
    --dev_speakers_frac 0.1 --no_selection --output_dir "$out"
  [ -f "$out/DONE" ] && SWEEP+=("$out")
done
if [ "${#SWEEP[@]}" -eq 0 ]; then
  echo "[FAIL] no sweep run finished; see $LOGS/"; exit 1
fi
"$PY" scripts/eval/run_lora_lr_sweep_eval.py "${SWEEP[@]}" --out results/lora_lr_sweep.json \
  2>&1 | tee "$LOGS/eval_lora_lr_sweep.log"
BEST_LR=$("$PY" -c "
import json; r = json.load(open('results/lora_lr_sweep.json'))
print(min(r, key=lambda k: r[k]['dev_cer_micro']).split('_lr')[1])")
echo "chosen LoRA LR (held-out-speaker micro CER): $BEST_LR" | tee results/lora_lr_chosen.txt

# 2. LoRA grid at the chosen learning rate
for r in 4 8 16 32; do
  for pct in 25 50 75 100; do
    frac=$(echo "scale=2; $pct/100" | bc)
    label="r${r}_frac${pct}"
    run_one "$label" "$RUNS/$label" \
      "$PY" scripts/train/finetune_whisper.py --dataset_path "$DS" --model_size small \
      --lora --lora_r "$r" --lora_alpha $((2 * r)) --data_fraction "$frac" --epochs 4.24 \
      --learning_rate "$BEST_LR" --no_selection --output_dir "$RUNS/$label"
  done
done

# 3. Full fine-tuning at the same data fractions and epoch budget
for pct in 25 50 75 100; do
  frac=$(echo "scale=2; $pct/100" | bc)
  label="fullft_frac${pct}"
  run_one "$label" "$RUNS/$label" \
    "$PY" scripts/train/finetune_whisper.py --dataset_path "$DS" --model_size small \
    --data_fraction "$frac" --epochs 4.24 --no_selection --output_dir "$RUNS/$label"
done

echo "=== Experiment 4 training complete $(date); decoding the NICT-Tib1 test set"
# run_rank_ablation_eval.py decodes at most 3 cells per call; 7 calls cover all 20 cells.
for i in 1 2 3 4 5 6 7; do
  "$PY" scripts/eval/run_rank_ablation_eval.py --limit 3 2>&1 | tee -a "$LOGS/eval_rank_ablation.log"
done
