"""Experiment 3: evaluate the target-corpus adaptation models on their own corpus's test set.

Scans runs/track_b/<corpus>/<arch>/DONE markers (written by run_track_b.sh); for any run not yet
in results/track_b_eval.json, loads <run>/final and decodes the test set. Writes predictions to
results/predictions/track_b/<corpus>__<arch>.json (scored by score.py) and quick micro scores to
results/track_b_eval.json.

The torch CPU thread count is capped at 2 to leave headroom for other jobs on the machine.

Usage: python run_track_b_eval.py   (no args; scans and evaluates whatever is newly done)
"""
import json
import os
import sys

import torch
torch.set_num_threads(2)

sys.path.insert(0, os.path.dirname(__file__))
from inference import load_whisper, transcribe_whisper, load_ctc, transcribe_ctc
from metrics import compute_all_metrics

DEVICE = "cuda"
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
RUNS_DIR = os.path.join(ROOT, "runs", "track_b")
OUT_PATH = os.path.join(ROOT, "results", "track_b_eval.json")
PRED_DIR = os.path.join(ROOT, "results", "predictions", "track_b")

WHISPER_BASE_IDS = {"whisper_tiny": "openai/whisper-tiny", "whisper_base": "openai/whisper-base", "whisper_small": "openai/whisper-small"}

CORPUS_DATASET_PATHS = {
    "tibmd_kham": "data/tibmd_muc/processed/kham",
    "xbmu_amdo31": "data/xbmu_amdo31/processed",
    "tibmd_amdo": "data/tibmd_muc/processed/amdo",
    "tibmd_utsang_lhasa": "data/tibmd_muc/processed/utsang_lhasa",
    "tibmd_utsang_shigatse": "data/tibmd_muc/processed/utsang_shigatse",
}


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


def find_done_runs():
    done = []
    if not os.path.isdir(RUNS_DIR):
        return done
    for corpus in sorted(os.listdir(RUNS_DIR)):
        corpus_dir = os.path.join(RUNS_DIR, corpus)
        if not os.path.isdir(corpus_dir):
            continue
        for arch in sorted(os.listdir(corpus_dir)):
            marker = os.path.join(corpus_dir, arch, "DONE")
            if os.path.isfile(marker):
                done.append((corpus, arch))
    return done


def main():
    from datasets import load_from_disk, Audio

    results = load_results()
    done_runs = find_done_runs()
    print(f"found {len(done_runs)} completed runs, {len(results)} already evaluated")

    ds_cache = {}

    for corpus, arch in done_runs:
        key = f"{corpus}__{arch}"
        pred_path = os.path.join(PRED_DIR, f"{key}.json")
        if key in results and os.path.exists(pred_path):
            continue

        if corpus not in CORPUS_DATASET_PATHS:
            print(f"[skip] unknown corpus {corpus}")
            continue

        if corpus not in ds_cache:
            ds_path = os.path.join(ROOT, CORPUS_DATASET_PATHS[corpus])
            ds = load_from_disk(ds_path)["test"]
            ds = ds.cast_column("audio", Audio(sampling_rate=16000))
            ds_cache[corpus] = (ds["transcription"], [row["array"] for row in ds["audio"]])
        references, audio_arrays = ds_cache[corpus]

        ckpt = os.path.join(RUNS_DIR, corpus, arch, "final")
        print(f"[start] {key}  ({len(references)} test utterances)  ckpt={ckpt}")

        os.makedirs(PRED_DIR, exist_ok=True)
        partial_path = os.path.join(PRED_DIR, f"{key}.partial.json")
        if arch in WHISPER_BASE_IDS:
            model, processor = load_whisper(ckpt, WHISPER_BASE_IDS[arch], device=DEVICE)
            preds = transcribe_whisper(model, processor, audio_arrays, device=DEVICE, checkpoint_path=partial_path)
        elif arch in ("wav2vec2_base", "hubert_base"):
            model, processor = load_ctc(ckpt, device=DEVICE)
            preds = transcribe_ctc(model, processor, audio_arrays, device=DEVICE, checkpoint_path=partial_path)
        else:
            print(f"[skip] unknown arch {arch}")
            continue

        del model
        if os.path.exists(partial_path):
            os.remove(partial_path)
        save_predictions(key, preds, references)
        metrics = compute_all_metrics(preds, references, device=-1)
        metrics["corpus"] = corpus
        metrics["arch"] = arch
        results[key] = metrics
        save_results(results)
        print(f"[done]  {key}  {metrics}")

    print("=== Track B eval scan complete ===")


if __name__ == "__main__":
    main()
