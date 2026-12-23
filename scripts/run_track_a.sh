#!/usr/bin/env bash
# Experiment 2 (zero-shot transfer): decode every (corpus, model) pair with the five published
# NICT-Tib1 models. run_zero_shot.py processes one pair per invocation (so memory is released
# between pairs) and checkpoints predictions per batch, so an interrupted pair only loses the
# in-flight batch. This loop calls it until all 25 pairs are done.
#
# Whisper pairs on the large test sets (2,000-4,000+ utterances) can take hours each, especially
# when a model falls into repetition loops; the per-pair time limit is therefore generous.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-.venv/bin/python}
TOTAL_PAIRS=25  # 5 corpora x 5 models

while true; do
  DONE_COUNT=$("$PY" -c "
import json, os
p = 'results/track_a_zero_shot.json'
print(len(json.load(open(p))) if os.path.exists(p) else 0)
")
  if [ "$DONE_COUNT" -ge "$TOTAL_PAIRS" ]; then
    echo "[track_a] all $TOTAL_PAIRS pairs done, exiting loop  $(date)"
    break
  fi
  echo "[track_a] $DONE_COUNT/$TOTAL_PAIRS pairs done, starting next  $(date)"
  "$PY" scripts/eval/run_zero_shot.py --limit 1 --max_minutes 1440
  sleep 5
done
