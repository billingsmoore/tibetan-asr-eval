"""Score the LoRA learning-rate sweep on held-out training speakers, never on the test set.

Each sweep run (finetune_whisper.py --lora --dev_speakers_frac F --no_selection) writes
<run>/dev_holdout.json with the row indices of the training speakers it held out. This script
transcribes those rows with the run's final (merged) adapter and reports corpus-level (micro)
CER, so the learning rate for the rank grid is chosen without touching the test split.

Usage: python run_lora_lr_sweep_eval.py RUN_DIR [RUN_DIR ...] --out results/lora_lr_sweep.json
"""
import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from inference import load_whisper_lora, transcribe_whisper

BASE_MODEL_ID = "openai/whisper-small"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import jiwer
    import torch
    from datasets import Audio, load_dataset, load_from_disk

    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for run in args.runs:
        key = os.path.basename(os.path.normpath(run))
        if key in results:
            print(f"[skip] {key}: {results[key]}")
            continue
        hold = json.load(open(os.path.join(run, "dev_holdout.json")))
        path = hold["dataset_path"]
        ds = (load_from_disk(path) if os.path.isdir(path) else load_dataset(path))[hold["split"]]
        ds = ds.select(hold["indices"]).cast_column("audio", Audio(sampling_rate=16000))
        refs = ds["transcription"]
        audio = [row["array"] for row in ds["audio"]]

        model, processor = load_whisper_lora(os.path.join(run, "final"), BASE_MODEL_ID, device="cuda")
        preds = transcribe_whisper(model, processor, audio, device="cuda")
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

        cfg = open(os.path.join(run, "train_result.txt")).read() if os.path.exists(os.path.join(run, "train_result.txt")) else ""
        results[key] = {"dev_cer_micro": jiwer.cer(refs, preds), "n_dev": len(refs),
                        "dev_speakers": hold["speakers"], "train_result": cfg}
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        with open(os.path.join(os.path.dirname(os.path.abspath(args.out)), f"lora_lr_sweep_{key}_preds.json"), "w") as f:
            json.dump({"predictions": preds, "references": refs}, f, ensure_ascii=False)
        print(f"[done] {key}: dev micro CER {results[key]['dev_cer_micro']:.4f} on {len(refs)} utterances")

    best = min(results.items(), key=lambda kv: kv[1]["dev_cer_micro"])
    print(f"best: {best[0]} ({best[1]['dev_cer_micro']:.4f})")


if __name__ == "__main__":
    main()
