"""Fine-tune Wav2Vec2 Base or HuBERT Base (CTC) on a processed dataset, standard fine-tune only.

Follows the original NICT-Tib1 benchmark's CTC recipe: builds a fresh character-level vocab
from the given dataset's own transcriptions (the character inventory differs across
dialects/corpora, so it is rebuilt per dataset rather than reused from NICT-Tib1), uses tsek (་)
as the word-delimiter token, and loads the pretrained backbone with a freshly initialized
lm_head sized to the new vocab. HuBERT is loaded via Wav2Vec2ForCTC, as in the original recipe.

Settings (Table 3 of the paper): 4000 steps, warmup 500, batch 2 x 8 accumulation, LR 1e-4,
fp16, gradient checkpointing. Nothing is evaluated during training; the final weights are saved
to <output_dir>/final.

Usage:
  python finetune_ctc.py --dataset_path data/xbmu_amdo31/processed --backbone wav2vec2 \
      --output_dir runs/track_b/xbmu_amdo31/wav2vec2_base
"""
import argparse
import json
import os

BACKBONE_IDS = {"wav2vec2": "facebook/wav2vec2-base", "hubert": "facebook/hubert-base-ls960"}
LR = 1.0e-4


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_path", required=True, nargs="+",
                   help="path(s) to processed dataset(s). Passing more than one POOLS their train "
                        "splits (mixed-corpus training), mirroring finetune_whisper.py.")
    p.add_argument("--stream_features", action="store_true",
                   help="do NOT precompute input_values into the .map() cache; keep the lazily-decoded "
                        "audio column and run the feature extractor per batch in the collator instead. "
                        "Numerically identical (same extractor, same resampling via the Audio feature, "
                        "same batches, same order) -- it only changes WHEN features are computed. "
                        "Useful for very large (e.g. pooled) training sets: precomputing raw float32 "
                        "waveforms for ~88k utterances produces a ~26GB Arrow cache that is read at random "
                        "offsets, which thrashes the page cache when it is larger than RAM. Off by default.")
    p.add_argument("--holdout_eval", type=int, default=None,
                   help="carve this many utterances out of the (pooled) train split instead of using "
                        "a real test split. NOTE for CTC specifically: this Trainer is built without "
                        "eval_dataset/compute_metrics, so nothing is evaluated during training and the "
                        "holdout affects only (a) which utterances are trained on and (b) the vocab, "
                        "which is built from train+eval transcriptions. It is used here so the pooled "
                        "CTC run trains on exactly the same utterances as the pooled Whisper run.")
    p.add_argument("--backbone", required=True, choices=["wav2vec2", "hubert"])
    p.add_argument("--output_dir", required=True)
    p.add_argument("--train_split", default="train")
    p.add_argument("--eval_split", default="test")
    p.add_argument("--max_steps", type=int, default=4000)
    p.add_argument("--data_fraction", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p


def main():
    args = build_parser().parse_args()

    from datasets import load_from_disk, load_dataset, Audio
    import shutil
    from transformers import (
        Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer, Wav2Vec2Processor,
        Wav2Vec2ForCTC, Wav2Vec2Config, TrainingArguments, Trainer,
    )
    import torch
    from dataclasses import dataclass
    from typing import Optional, Union, List, Dict
    import evaluate

    backbone_id = BACKBONE_IDS[args.backbone]

    paths = args.dataset_path
    if len(paths) == 1 and not args.holdout_eval:
        dataset = load_from_disk(paths[0])
        train_ds = dataset[args.train_split]
        eval_ds = dataset[args.eval_split]
    else:
        # Mixed-corpus training (not used in the paper). Mirrors finetune_whisper.py's pooling
        # exactly -- same corpus order, columns, shuffle seed and holdout size -- so a pooled CTC
        # model trains on the same utterances as a pooled Whisper model.
        from datasets import concatenate_datasets
        parts = []
        for path in paths:
            d = (load_from_disk(path) if os.path.isdir(path) else load_dataset(path))[args.train_split]
            tag = os.path.basename(os.path.normpath(path))
            keep = [c for c in ("audio", "transcription") if c in d.column_names]
            d = d.remove_columns([c for c in d.column_names if c not in keep])
            d = d.cast_column("audio", Audio(sampling_rate=16000))
            parts.append(d)
            print(f"[pool] {tag}: {len(d)} train utterances")
        train_ds = concatenate_datasets(parts).shuffle(seed=args.seed)
        print(f"[pool] total: {len(train_ds)} train utterances from {len(parts)} corpora")
        k = args.holdout_eval
        eval_ds = train_ds.select(range(k))
        train_ds = train_ds.select(range(k, len(train_ds)))
        print(f"[pool] held out {k} utterances from pooled train; {len(train_ds)} remain for "
              f"training. No test split is touched.")

    if args.data_fraction < 1.0:
        n = len(train_ds)
        k = int(round(n * args.data_fraction))
        train_ds = train_ds.shuffle(seed=args.seed).select(range(k))
        print(f"subsampled train set: {n} -> {k} ({args.data_fraction:.0%})")

    # build vocab fresh from this dataset's own transcriptions (train+eval)
    all_text = "".join(train_ds["transcription"]) + "".join(eval_ds["transcription"])
    chars = sorted(set(all_text))
    vocab_dict = {c: i for i, c in enumerate(chars)}
    if " " in vocab_dict:
        vocab_dict["་"] = vocab_dict.pop(" ")
    elif "་" not in vocab_dict:
        vocab_dict["་"] = len(vocab_dict)
    # Re-index contiguously before appending the specials. The space->tsek merge above assumes
    # tsek is NOT already present: when the training text contains BOTH a literal space and a
    # tsek, `vocab_dict["་"] = vocab_dict.pop(" ")` overwrites tsek's existing entry, leaving a
    # hole in the index sequence. len(vocab_dict) then undercounts the max index, so [UNK]/[PAD]
    # collide with a real character and [PAD] lands at exactly tokenizer.vocab_size -- which
    # surfaces much later and far from the cause as
    #     RuntimeError: blank must be in label range
    # because Wav2Vec2ForCTC uses pad_token_id as the CTC blank.
    # Of the corpora used here only NICT-Tib1 contains both characters.
    vocab_dict = {c: i for i, c in enumerate(sorted(vocab_dict, key=vocab_dict.get))}
    vocab_dict["[UNK]"] = len(vocab_dict)
    vocab_dict["[PAD]"] = len(vocab_dict)
    assert sorted(vocab_dict.values()) == list(range(len(vocab_dict))), \
        "vocab indices must be contiguous 0..N-1 or the CTC blank falls outside label range"

    os.makedirs(args.output_dir, exist_ok=True)
    vocab_path = os.path.join(args.output_dir, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab_dict, f, ensure_ascii=False)
    print(f"vocab size: {len(vocab_dict)}")

    feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
    tokenizer = Wav2Vec2CTCTokenizer(vocab_path, unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="་")
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    config = Wav2Vec2Config.from_pretrained(backbone_id)
    config.vocab_size = processor.tokenizer.vocab_size
    # CRITICAL: Wav2Vec2ForCTC uses config.pad_token_id as the CTC blank token internally
    # (passed as `blank` to nn.CTCLoss). The base model's config defaults this to 0, which
    # has nothing to do with our custom vocab -- our own [PAD] token is placed at the END of
    # vocab_dict above. Without this line, the model trains using index 0 as blank (so
    # training "works"/converges), but the tokenizer's decode() only knows to silently drop
    # its OWN registered pad token (the real [PAD], at the end) -- so every blank prediction
    # at index 0 gets decoded as whatever real character happens to occupy that vocab slot,
    # filling the predictions with spurious repeated characters.
    config.pad_token_id = tokenizer.pad_token_id
    model = Wav2Vec2ForCTC.from_pretrained(backbone_id, config=config)
    model.lm_head = torch.nn.Linear(model.lm_head.in_features, tokenizer.vocab_size, bias=True)

    from shard_utils import cap_shard_size
    cap_shard_size(model)  # every save (Trainer checkpoints + our own final save) capped at 500MB/shard

    train_ds = train_ds.cast_column("audio", Audio(sampling_rate=16000))
    eval_ds = eval_ds.cast_column("audio", Audio(sampling_rate=16000))

    def prepare(batch):
        audio = batch["audio"]
        batch["input_values"] = processor(audio["array"], sampling_rate=audio["sampling_rate"]).input_values[0]
        with processor.as_target_processor():
            batch["labels"] = processor(batch["transcription"]).input_ids
        return batch

    # See finetune_whisper.py's identical block for why an explicit cache_file_name is used:
    # .map()'s default cache sits next to the source dataset dir and accumulates across runs.
    map_cache_dir = os.path.join(args.output_dir, "_map_cache")
    shutil.rmtree(map_cache_dir, ignore_errors=True)  # defensive: stale leftovers from a crashed prior attempt
    os.makedirs(map_cache_dir, exist_ok=True)

    keep_cols = train_ds.column_names
    if args.stream_features:
        # Map labels only, and KEEP the audio column. The Audio feature stores just a path/bytes
        # reference in Arrow and decodes (and resamples to 16kHz -- some of the corpora are
        # natively 44.1kHz) lazily on __getitem__, so the cache stays a few MB instead of 26GB
        # and peak memory is bounded by batch size rather than dataset size.
        def prepare_labels(batch):
            with processor.as_target_processor():
                batch["labels"] = processor(batch["transcription"]).input_ids
            return batch

        drop = [c for c in keep_cols if c != "audio"]
        # num_proc=1: the workers would each hold decoded audio, and the point here is to cap memory.
        train_ds = train_ds.map(prepare_labels, remove_columns=drop, num_proc=1,
                                cache_file_name=os.path.join(map_cache_dir, "train.arrow"))
        eval_ds = eval_ds.map(prepare_labels, remove_columns=drop, num_proc=1,
                              cache_file_name=os.path.join(map_cache_dir, "eval.arrow"))
    else:
        train_ds = train_ds.map(prepare, remove_columns=keep_cols, num_proc=4,
                                 cache_file_name=os.path.join(map_cache_dir, "train.arrow"))
        eval_ds = eval_ds.map(prepare, remove_columns=keep_cols, num_proc=4,
                               cache_file_name=os.path.join(map_cache_dir, "eval.arrow"))

    @dataclass
    class DataCollatorCTCWithPadding:
        processor: Wav2Vec2Processor
        padding: Union[bool, str] = True

        stream: bool = False

        def __call__(self, features: List[Dict[str, Union[List[int], "torch.Tensor"]]]) -> Dict[str, "torch.Tensor"]:
            if self.stream:
                # identical to the precomputed path, just evaluated now instead of during .map()
                input_features = [
                    {"input_values": self.processor(f["audio"]["array"],
                                                    sampling_rate=f["audio"]["sampling_rate"]).input_values[0]}
                    for f in features
                ]
            else:
                input_features = [{"input_values": f["input_values"]} for f in features]
            label_features = [{"input_ids": f["labels"]} for f in features]
            batch = self.processor.pad(input_features, padding=True, return_tensors="pt")
            with self.processor.as_target_processor():
                labels_batch = self.processor.pad(label_features, padding=True, return_tensors="pt")
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
            batch["labels"] = labels
            return batch

    data_collator = DataCollatorCTCWithPadding(processor=processor, padding=True,
                                               stream=args.stream_features)

    cer_metric = evaluate.load("cer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        import numpy as np
        pred_ids = np.argmax(pred_ids, axis=-1) if pred_ids.ndim == 3 else pred_ids
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str = tokenizer.batch_decode(pred_ids)
        label_str = tokenizer.batch_decode(label_ids, group_tokens=False)
        return {"cer": cer_metric.compute(predictions=pred_str, references=label_str)}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=LR,
        warmup_steps=500,
        max_steps=args.max_steps,
        gradient_checkpointing=True,
        fp16=True,
        per_device_eval_batch_size=2,
        save_steps=1000,
        logging_steps=25,
        save_total_limit=1,
        # With --stream_features the dataset carries an "audio" column that Wav2Vec2ForCTC.forward
        # does not accept, so the Trainer's default column pruning would strip it before the
        # collator (which needs it) ever runs. Harmless to leave True in the precomputed path,
        # but set from the same flag so the two stay in sync.
        remove_unused_columns=not args.stream_features,
    )

    trainer = Trainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
    )

    # See finetune_whisper.py's identical block: resume from a mid-training checkpoint if one
    # exists for this exact run (e.g. a previous attempt was interrupted).
    from transformers.trainer_utils import get_last_checkpoint
    last_checkpoint = get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None
    if last_checkpoint is not None:
        print(f"resuming from checkpoint: {last_checkpoint}")

    result = trainer.train(resume_from_checkpoint=last_checkpoint)
    print(result)

    model.save_pretrained(os.path.join(args.output_dir, "final"))
    processor.save_pretrained(os.path.join(args.output_dir, "final"))
    with open(os.path.join(args.output_dir, "train_result.txt"), "w") as f:
        f.write(str(result))

    # See finetune_whisper.py's identical cleanup step: the Trainer's checkpoint-N dir carries
    # the full optimizer state, which is not needed once the "final" save exists.
    import glob
    for ckpt_dir in glob.glob(os.path.join(args.output_dir, "checkpoint-*")):
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    # also clean up the .map() cache now that training is done and it's no longer needed
    shutil.rmtree(map_cache_dir, ignore_errors=True)

    # See finetune_whisper.py's identical block -- .shuffle() (--data_fraction) also caches into
    # the source dataset dir, separate from the .map() cache above.
    # args.dataset_path is a list (nargs="+"), one entry per pooled corpus -- sweep each.
    for ds_path in args.dataset_path:
        if os.path.isdir(ds_path):
            for cache_file in glob.glob(os.path.join(ds_path, "**", "cache-*.arrow"), recursive=True):
                os.remove(cache_file)


if __name__ == "__main__":
    main()
