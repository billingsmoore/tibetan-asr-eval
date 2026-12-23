"""Experiment 4: evaluate the rank-by-data ablation checkpoints on the NICT-Tib1 test set.

Cells: LoRA r in {4,8,16,32} x data fraction in {25,50,75,100}%, plus full fine-tuning at the
same four fractions (20 cells, trained by run_rank_ablation.sh). All are decoded on the NICT-Tib1
test set (billingsmoore/nict-tib1, 1,547 utterances).

LoRA checkpoints save only the PEFT adapter (adapter_config.json + adapter_model.safetensors);
inference.load_whisper_lora() loads the base model, applies the adapter and merges it before
decoding. Full fine-tuning checkpoints (fullft_*) save a complete model and use load_whisper().

Writes predictions to results/predictions/rank_ablation/<cell>.json (scored by score.py) and
quick micro scores to results/rank_ablation_eval.json. Resumable: predictions are checkpointed
per batch, and a cell whose predictions file already exists is skipped.

Usage: python run_rank_ablation_eval.py [--limit N]  (at most N new cells per invocation,
  default 3, so memory is released between chunks; run repeatedly until complete)
"""
import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from inference import load_whisper, load_whisper_lora, transcribe_whisper
from metrics import compute_all_metrics

DEVICE = "cuda"
BASE_MODEL_ID = "openai/whisper-small"
RUNS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "rank_ablation")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "results", "rank_ablation_eval.json")
PRED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "predictions", "rank_ablation")

RANKS = [4, 8, 16, 32]
FRACS = [25, 50, 75, 100]
CELLS = []
for r in RANKS:
    for pct in FRACS:
        CELLS.append({"label": f"r{r}_frac{pct}", "lora": True, "rank": r, "frac": pct})
for pct in FRACS:
    CELLS.append({"label": f"fullft_frac{pct}", "lora": False, "rank": None, "frac": pct})


def load_results():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            return json.load(f)
    return {}


def save_results(results):
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def save_predictions(key, predictions, references):
    os.makedirs(PRED_DIR, exist_ok=True)
    with open(os.path.join(PRED_DIR, f"{key}.json"), "w") as f:
        json.dump({"predictions": predictions, "references": references}, f, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3, help="max new cells to process this invocation")
    args = parser.parse_args()

    from datasets import load_dataset, Audio
    ds = load_dataset("billingsmoore/nict-tib1", split="test")
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    references = ds["transcription"]
    audio_arrays = [row["array"] for row in ds["audio"]]
    print(f"[NICT-Tib1 test set] {len(references)} utterances")

    results = load_results()
    done_this_run = 0

    for cell in CELLS:
        if done_this_run >= args.limit:
            break
        key = cell["label"]
        if key in results and os.path.exists(os.path.join(PRED_DIR, f"{key}.json")):
            continue

        ckpt_dir = os.path.join(RUNS_DIR, key, "final")
        if not os.path.isdir(ckpt_dir):
            print(f"[skip] {key}: no final checkpoint at {ckpt_dir}")
            continue

        print(f"[start] {key}")
        os.makedirs(PRED_DIR, exist_ok=True)
        ckpt_path = os.path.join(PRED_DIR, f"{key}.partial.json")

        if cell["lora"]:
            model, processor = load_whisper_lora(ckpt_dir, BASE_MODEL_ID, device=DEVICE)
        else:
            model, processor = load_whisper(ckpt_dir, BASE_MODEL_ID, device=DEVICE)
        preds = transcribe_whisper(model, processor, audio_arrays, device=DEVICE, checkpoint_path=ckpt_path)

        del model, processor
        gc.collect()
        import torch
        torch.cuda.empty_cache()

        save_predictions(key, preds, references)
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
        metrics = compute_all_metrics(preds, references, device=-1)  # -1 = CPU for the bert pipeline
        metrics["rank"] = cell["rank"]
        metrics["data_fraction"] = cell["frac"]
        metrics["lora"] = cell["lora"]
        results[key] = metrics
        save_results(results)
        print(f"[done]  {key}  {metrics}")
        done_this_run += 1

    print(f"=== Rank ablation eval chunk complete: {done_this_run} new cells processed this invocation ===")


if __name__ == "__main__":
    main()
