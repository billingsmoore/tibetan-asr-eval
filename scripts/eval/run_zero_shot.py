"""Experiment 2: zero-shot transfer of the five NICT-Tib1 (Lhasa) models.

Evaluates the five published NICT-Tib1 full-fine-tune models (billingsmoore/tibetan-asr-nict-tib1-*)
on each additional corpus subset's test set, with no target-corpus training. Writes the
per-utterance predictions to results/predictions/track_a/<corpus>__<model>.json (scored by
score.py) and quick micro scores to results/track_a_zero_shot.json.

Memory: each invocation processes at most --limit (corpus, model) pairs and then exits, so the
memory held by Whisper, BERT-UPOS and botok is released between chunks. run_track_a.sh calls
this script in a loop until all 25 pairs are done. Predictions are checkpointed per batch, so an
interrupted pair resumes where it stopped.

Usage:
  python run_zero_shot.py [--limit N] [--max_minutes M] [--num_threads T]
"""
import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from inference import load_whisper, transcribe_whisper, load_ctc, transcribe_ctc
from metrics import compute_all_metrics

DEVICE = "cuda"

MODELS = {
    "whisper_tiny": {"type": "whisper", "repo": "billingsmoore/tibetan-asr-nict-tib1-whisper-tiny", "base": "openai/whisper-tiny"},
    "whisper_base": {"type": "whisper", "repo": "billingsmoore/tibetan-asr-nict-tib1-whisper-base", "base": "openai/whisper-base"},
    "whisper_small": {"type": "whisper", "repo": "billingsmoore/tibetan-asr-nict-tib1-whisper-small", "base": "openai/whisper-small"},
    "wav2vec2_base": {"type": "ctc", "repo": "billingsmoore/tibetan-asr-nict-tib1-wav2vec2-base"},
    "hubert_base": {"type": "ctc", "repo": "billingsmoore/tibetan-asr-nict-tib1-hubert-base"},
}

# "Ü-Tsang" is not one dialect: the MUC Ü-Tsang data is split into Lhasa and Shigatse subsets.
# Must stay in sync with scripts/data_prep/tibmd_muc.py's GROUPS and run_track_b.sh's CORPORA.
CORPORA = {
    "xbmu_amdo31": {"path": "data/xbmu_amdo31/processed", "split": "test"},
    "tibmd_amdo": {"path": "data/tibmd_muc/processed/amdo", "split": "test"},
    "tibmd_kham": {"path": "data/tibmd_muc/processed/kham", "split": "test"},
    "tibmd_utsang_lhasa": {"path": "data/tibmd_muc/processed/utsang_lhasa", "split": "test"},
    "tibmd_utsang_shigatse": {"path": "data/tibmd_muc/processed/utsang_shigatse", "split": "test"},
}

OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "results", "track_a_zero_shot.json")
PRED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "predictions", "track_a")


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
    # Saved so per-utterance edit counts, correlations and paired tests (score.py) can be
    # computed without re-running inference.
    os.makedirs(PRED_DIR, exist_ok=True)
    with open(os.path.join(PRED_DIR, f"{key}.json"), "w") as f:
        json.dump({"predictions": predictions, "references": references}, f, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2, help="max new (corpus,model) pairs to process this invocation")
    parser.add_argument("--max_minutes", type=float, default=90,
                         help="stop starting new pairs once this wall-clock budget is exceeded")
    parser.add_argument("--num_threads", type=int, default=2,
                         help="torch CPU thread cap; leaves CPU headroom for other jobs (e.g. GPU training "
                              "data loaders) on small machines")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.num_threads)

    import time
    start_time = time.monotonic()

    from datasets import load_from_disk, Audio

    results = load_results()
    done_this_run = 0

    for corpus_name, corpus_cfg in CORPORA.items():
        if done_this_run >= args.limit:
            break
        elapsed_min = (time.monotonic() - start_time) / 60
        if elapsed_min >= args.max_minutes:
            print(f"[stop] {elapsed_min:.1f} min elapsed, over --max_minutes={args.max_minutes} budget; "
                  f"not starting {corpus_name}")
            break

        # only load the dataset if this corpus actually has pending pairs, to avoid paying
        # the load cost when everything in it is already done
        pending_models = [
            m for m in MODELS
            if not (f"{corpus_name}__{m}" in results and os.path.exists(os.path.join(PRED_DIR, f"{corpus_name}__{m}.json")))
        ]
        if not pending_models:
            continue

        ds = load_from_disk(corpus_cfg["path"])[corpus_cfg["split"]]
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        references = ds["transcription"]
        audio_arrays = [row["array"] for row in ds["audio"]]
        print(f"[{corpus_name}] {len(references)} test utterances, {len(pending_models)} pending models")

        for model_name in pending_models:
            if done_this_run >= args.limit:
                break
            elapsed_min = (time.monotonic() - start_time) / 60
            if elapsed_min >= args.max_minutes:
                print(f"[stop] {elapsed_min:.1f} min elapsed, over --max_minutes={args.max_minutes} budget; "
                      f"not starting {corpus_name}__{model_name}")
                break
            model_cfg = MODELS[model_name]
            key = f"{corpus_name}__{model_name}"

            print(f"[start] {key}")
            os.makedirs(PRED_DIR, exist_ok=True)
            ckpt_path = os.path.join(PRED_DIR, f"{key}.partial.json")
            if model_cfg["type"] == "whisper":
                model, processor = load_whisper(model_cfg["repo"], model_cfg["base"], device=DEVICE)
                preds = transcribe_whisper(model, processor, audio_arrays, device=DEVICE, checkpoint_path=ckpt_path)
            else:
                model, processor = load_ctc(model_cfg["repo"], device=DEVICE)
                preds = transcribe_ctc(model, processor, audio_arrays, device=DEVICE, checkpoint_path=ckpt_path)

            del model, processor
            gc.collect()
            save_predictions(key, preds, references)
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)
            metrics = compute_all_metrics(preds, references, device=-1)  # -1 = CPU for the bert pipeline
            metrics["corpus"] = corpus_name
            metrics["model"] = model_name
            results[key] = metrics
            save_results(results)
            print(f"[done]  {key}  {metrics}")
            done_this_run += 1

        del ds, references, audio_arrays
        gc.collect()

    print(f"=== Track A chunk complete: {done_this_run} new pairs processed this invocation ===")


if __name__ == "__main__":
    main()
