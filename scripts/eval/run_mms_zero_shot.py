"""Zero-shot MMS-1B-all (Tibetan adapter, "bod") on every test set: an external reference model.

MMS is not fine-tuned here: facebook/mms-1b-all with its released Tibetan adapter, greedy CTC
decoding. Clips longer than MAX_SEC seconds are decoded in CHUNK_SEC pieces whose outputs are
joined. Writes predictions only, in the same {"predictions", "references"} format as the other
experiments, to results/predictions/mms_zero_shot/<corpus>__mms_1b_all.json; scores are computed
by scripts/eval/score.py with the same counting as every other cell.

The NICT-Tib1 test set is read from data/nict_tib1 (a saved copy of billingsmoore/nict-tib1, see
the README).

Usage: python run_mms_zero_shot.py [--corpora nict_tib1 xbmu_amdo31 ...] [--limit N] [--device cuda|mps]
                                   [--data_root DIR]
"""
import argparse
import json
import os

import torch

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
MODEL_ID = "facebook/mms-1b-all"
MAX_SEC, CHUNK_SEC = 40, 30
PATHS = {
    "nict_tib1": "data/nict_tib1",
    "xbmu_amdo31": "data/xbmu_amdo31/processed",
    "tibmd_amdo": "data/tibmd_muc/processed/amdo",
    "tibmd_kham": "data/tibmd_muc/processed/kham",
    "tibmd_utsang_lhasa": "data/tibmd_muc/processed/utsang_lhasa",
    "tibmd_utsang_shigatse": "data/tibmd_muc/processed/utsang_shigatse",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", nargs="+", default=list(PATHS))
    ap.add_argument("--limit", type=int, default=None, help="first N test utterances (format probe)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--data_root", default=None,
                   help="folder of packed test sets, one <corpus>/ DatasetDict per corpus (overrides PATHS)")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results", "predictions", "mms_zero_shot"))
    args = ap.parse_args()

    from datasets import load_from_disk, Audio
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    processor = AutoProcessor.from_pretrained(MODEL_ID, target_lang="bod")
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, target_lang="bod", ignore_mismatched_sizes=True)
    model.to(args.device).eval()
    if args.device in ("cuda", "mps"):
        model.half()
    os.makedirs(args.out_dir, exist_ok=True)

    for corpus in args.corpora:
        out = os.path.join(args.out_dir, f"{corpus}__mms_1b_all.json")
        if os.path.exists(out) and args.limit is None:
            print(f"[skip] {corpus}")
            continue
        src = os.path.join(args.data_root, corpus) if args.data_root else os.path.join(ROOT, PATHS[corpus])
        ds = load_from_disk(src)["test"]
        if args.limit:
            ds = ds.select(range(args.limit))
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        refs, preds = ds["transcription"], []
        chunked = []  # utterances longer than MAX_SEC are decoded in CHUNK_SEC pieces (memory)
        def decode(arrays):
            inp = processor(arrays, sampling_rate=16000, return_tensors="pt", padding=True)
            x = inp.input_values.to(args.device)
            mask = inp.get("attention_mask")
            with torch.no_grad():
                logits = model(x.half() if args.device in ("cuda", "mps") else x,
                               attention_mask=None if mask is None else mask.to(args.device)).logits
            texts = processor.batch_decode(logits.argmax(-1))
            del logits, x
            if args.device == "mps":
                torch.mps.empty_cache()  # the MPS cache otherwise grows past the memory cap
            return texts
        for i in range(0, len(ds), args.batch_size):
            batch = [a["array"] for a in ds[i:i + args.batch_size]["audio"]]
            short = [j for j, a in enumerate(batch) if len(a) <= MAX_SEC * 16000]
            hyps = [None] * len(batch)
            if short:
                for j, h in zip(short, decode([batch[j] for j in short])):
                    hyps[j] = h
            for j, a in enumerate(batch):
                if hyps[j] is None:
                    step = CHUNK_SEC * 16000
                    hyps[j] = "".join(decode([a[k:k + step]])[0] for k in range(0, len(a), step))
                    chunked.append(i + j)
            preds.extend(hyps)
            if i % (args.batch_size * 50) == 0:
                print(f"{corpus}: {i + len(batch)}/{len(ds)}", flush=True)
        if args.limit:
            for r, p in zip(refs, preds):
                print(f"REF {r}\nHYP {p}\n")
            continue
        with open(out, "w") as f:
            json.dump({"predictions": preds, "references": refs, "model": MODEL_ID, "adapter": "bod",
                       "chunked_over_sec": MAX_SEC, "chunk_sec": CHUNK_SEC, "chunked_indices": chunked},
                      f, ensure_ascii=False)
        print(f"[done] {corpus}: {len(preds)} utterances -> {out}", flush=True)


if __name__ == "__main__":
    main()
