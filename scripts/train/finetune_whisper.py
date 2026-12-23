"""Fine-tune Whisper (Tiny/Base/Small) on a processed dataset, full fine-tuning or LoRA.

Settings (Table 3 of the paper): max_steps=4000 (or --epochs), warmup=500, per-device train
batch=2, grad accum=8 (effective batch 16), fp16, gradient checkpointing for full fine-tuning
only (LoRA runs without it), size-specific learning rates (LR_BY_SIZE) unless --learning_rate
is given. LoRA adapters target q/k/v/out projections and both feed-forward layers.

All runs reported in the paper use --no_selection: the fixed budget is trained and the final
weights are kept. Without it, the Trainer evaluates on --eval_split every --save_steps (with
generation_max_length=225) and keeps the checkpoint with the lowest CER.

Usage:
  # target-corpus adaptation (Experiment 3)
  python finetune_whisper.py --dataset_path data/xbmu_amdo31/processed --model_size small \
      --no_selection --output_dir runs/track_b/xbmu_amdo31/whisper_small

  # rank-by-data ablation cell (Experiment 4): LoRA r=16, 50% of NICT-Tib1 training data
  python finetune_whisper.py --dataset_path billingsmoore/nict-tib1 --model_size small \
      --lora --lora_r 16 --lora_alpha 32 --data_fraction 0.5 --epochs 4.24 \
      --learning_rate 1e-3 --no_selection --output_dir runs/rank_ablation/r16_frac50
"""
import argparse
import math
import os

LR_BY_SIZE = {"tiny": 3.75e-5, "base": 2.5e-5, "small": 1.25e-5}
MODEL_ID_BY_SIZE = {"tiny": "openai/whisper-tiny", "base": "openai/whisper-base", "small": "openai/whisper-small"}


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_path", required=True, nargs="+",
                   help="path(s) to saved DatasetDict(s) with train/test splits, 'audio' column as plain "
                        "file paths. Passing more than one POOLS their train splits (mixed-corpus "
                        "training); the eval split is then taken from --eval_dataset_path, since a pooled "
                        "eval set would not be comparable to any single-corpus result.")
    p.add_argument("--eval_dataset_path", default=None,
                   help="dataset to take --eval_split from. Defaults to the single --dataset_path.")
    p.add_argument("--holdout_eval", type=int, default=None,
                   help="carve this many utterances out of the (pooled) train split to serve as the "
                        "training-time eval set, instead of using a real test split. Intended for "
                        "mixed-corpus runs: selecting checkpoints on any single corpus's test set would "
                        "bias the pooled model toward that corpus, and there is no pooled dev split "
                        "available (only XBMU-AMDO31 ships one).")
    p.add_argument("--model_size", required=True, choices=["tiny", "base", "small"])
    p.add_argument("--output_dir", required=True)
    p.add_argument("--train_split", default="train")
    p.add_argument("--eval_split", default="test")
    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--max_steps", type=int, default=4000, help="ignored if --epochs is set")
    p.add_argument("--epochs", type=float, default=None,
                   help="if set, overrides max_steps: steps = round(epochs * n_train / effective_batch_size)")
    p.add_argument("--data_fraction", type=float, default=1.0,
                   help="randomly subsample this fraction of the train split (fixed seed), preserving all speakers")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_steps", type=int, default=1000)
    p.add_argument("--learning_rate", type=float, default=None,
                   help="override the size-based default (LR_BY_SIZE), e.g. for a LoRA learning-rate sweep")
    p.add_argument("--dev_speakers_frac", type=float, default=None,
                   help="hold out this fraction of training speakers (seeded) as a dev set for "
                        "hyperparameter choice; their row indices go to <output_dir>/dev_holdout.json")
    p.add_argument("--no_selection", action="store_true",
                   help="train the fixed budget and keep the final weights: no evaluation during training "
                        "and no best-checkpoint selection. Without this flag the best checkpoint by CER on "
                        "--eval_split (default: test) is kept, which selects on the test set.")
    return p


def main():
    p_ = build_parser()
    args = p_.parse_args()

    from datasets import load_from_disk, load_dataset, Audio
    import shutil
    from transformers import (
        WhisperFeatureExtractor, WhisperTokenizer, WhisperProcessor,
        WhisperForConditionalGeneration, Seq2SeqTrainingArguments, Seq2SeqTrainer,
    )
    import torch
    from dataclasses import dataclass
    from typing import Any, Dict, List, Union
    import evaluate

    model_id = MODEL_ID_BY_SIZE[args.model_size]
    lr = args.learning_rate if args.learning_rate is not None else LR_BY_SIZE[args.model_size]
    print(f"learning rate {lr}; checkpoint selection: {'none (final weights)' if args.no_selection else 'best CER on ' + args.eval_split}")

    def _load(path):
        if os.path.isdir(path):
            return load_from_disk(path)
        return load_dataset(path)  # HF Hub dataset id, e.g. billingsmoore/nict-tib1

    paths = args.dataset_path
    if len(paths) == 1:
        dataset = _load(paths[0])
        train_ds = dataset[args.train_split]
        eval_ds = _load(args.eval_dataset_path)[args.eval_split] if args.eval_dataset_path else dataset[args.eval_split]
        if args.dev_speakers_frac:
            # Hold out whole training speakers as a dev set for hyperparameter choice (e.g. the
            # LoRA learning-rate sweep), so no choice is made on the test split. The held-out
            # row indices are saved for scripts/eval/run_lora_lr_sweep_eval.py.
            import json, random
            spk = train_ds["speaker_id"]
            speakers = sorted(set(spk))
            n_dev = max(1, round(len(speakers) * args.dev_speakers_frac))
            dev_spk = set(random.Random(args.seed).sample(speakers, n_dev))
            dev_idx = [i for i, s in enumerate(spk) if s in dev_spk]
            train_idx = [i for i, s in enumerate(spk) if s not in dev_spk]
            os.makedirs(args.output_dir, exist_ok=True)
            with open(os.path.join(args.output_dir, "dev_holdout.json"), "w") as f:
                json.dump({"dataset_path": paths[0], "split": args.train_split, "seed": args.seed,
                           "speakers": sorted(dev_spk), "indices": dev_idx}, f)
            train_ds = train_ds.select(train_idx)
            print(f"[dev] held out {n_dev}/{len(speakers)} training speakers ({len(dev_idx)} utterances) "
                  f"as a dev set; {len(train_idx)} remain for training. The test split is not used.")
    else:
        # Mixed-corpus training (not used in the paper). Pool the TRAIN splits only; every test
        # split stays untouched so the pooled model can be scored against exactly the same test
        # sets as the single-corpus models.
        if not args.eval_dataset_path and not args.holdout_eval:
            p_.error("pooling requires --holdout_eval N (preferred) or --eval_dataset_path")
        from datasets import concatenate_datasets
        parts = []
        for path in paths:
            d = _load(path)[args.train_split]
            tag = os.path.basename(os.path.normpath(path))
            # uid and speaker_id are per-corpus local identifiers and DO collide across the
            # TIBMD subsets (197 uids appear in more than one corpus). Namespace them so the
            # pooled set has unambiguous ids; nothing downstream depends on their format.
            keep = [c for c in ("audio", "transcription") if c in d.column_names]
            d = d.remove_columns([c for c in d.column_names if c not in keep])
            # Corpora disagree on the 'audio' column type: the local prepared sets store plain
            # file-path strings, the HF-hosted NICT-Tib1 stores a decoded Audio feature.
            # concatenate_datasets refuses to align those, so normalise every part to Audio
            # first -- the same cast the single-corpus path applies below, just moved earlier.
            d = d.cast_column("audio", Audio(sampling_rate=16000))
            parts.append(d)
            print(f"[pool] {tag}: {len(d)} train utterances")
        train_ds = concatenate_datasets(parts).shuffle(seed=args.seed)
        print(f"[pool] total: {len(train_ds)} train utterances from {len(parts)} corpora")
        if args.holdout_eval:
            k = args.holdout_eval
            eval_ds = train_ds.select(range(k))
            train_ds = train_ds.select(range(k, len(train_ds)))
            print(f"[pool] held out {k} utterances from pooled train as the training-time eval set; "
                  f"{len(train_ds)} remain for training. No test split is touched.")
        else:
            eval_ds = _load(args.eval_dataset_path)[args.eval_split]

    if args.data_fraction < 1.0:
        n = len(train_ds)
        k = int(round(n * args.data_fraction))
        train_ds = train_ds.shuffle(seed=args.seed).select(range(k))
        print(f"subsampled train set: {n} -> {k} ({args.data_fraction:.0%})")

    train_ds = train_ds.cast_column("audio", Audio(sampling_rate=16000))
    eval_ds = eval_ds.cast_column("audio", Audio(sampling_rate=16000))

    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_id)
    tokenizer = WhisperTokenizer.from_pretrained(model_id, language="bo", task="transcribe")
    processor = WhisperProcessor.from_pretrained(model_id, language="bo", task="transcribe")

    def prepare(batch):
        audio = batch["audio"]
        batch["input_features"] = feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
        batch["labels"] = tokenizer(batch["transcription"], max_length=448, truncation=True).input_ids
        return batch

    # .map()'s default cache location is next to the SOURCE dataset dir
    # (data/<corpus>/processed/...), so repeated runs silently accumulate tens of GB there.
    # Global settings (HF_DATASETS_CACHE, datasets.disable_caching()) do not apply to datasets
    # loaded with load_from_disk(), or redirect to /tmp, which may be a small RAM-backed tmpfs.
    # An explicit cache_file_name under the run's output dir is the reliable redirect.
    map_cache_dir = os.path.join(args.output_dir, "_map_cache")
    shutil.rmtree(map_cache_dir, ignore_errors=True)  # defensive: stale leftovers from a crashed prior attempt
    os.makedirs(map_cache_dir, exist_ok=True)

    keep_cols = train_ds.column_names
    train_ds = train_ds.map(prepare, remove_columns=keep_cols, num_proc=2,
                             cache_file_name=os.path.join(map_cache_dir, "train.arrow"))
    eval_ds = eval_ds.map(prepare, remove_columns=keep_cols, num_proc=2,
                           cache_file_name=os.path.join(map_cache_dir, "eval.arrow"))

    effective_batch = 2 * 8  # per_device_train_batch_size * gradient_accumulation_steps
    if args.epochs is not None:
        max_steps = max(1, round(args.epochs * len(train_ds) / effective_batch))
    else:
        max_steps = args.max_steps
    print(f"training for {max_steps} steps ({max_steps * effective_batch / len(train_ds):.2f} epochs over {len(train_ds)} examples)")

    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    model.generation_config.language = "bo"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    if args.lora:
        from peft import get_peft_model, LoraConfig
        lora_config = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", target_modules=["k_proj", "q_proj", "v_proj", "out_proj", "fc1", "fc2"],
        )
        model = get_peft_model(model, lora_config)
        model.generation_config.language = "bo"
        model.generation_config.task = "transcribe"
        model.generation_config.forced_decoder_ids = None

    from shard_utils import cap_shard_size
    cap_shard_size(model)  # every save (Trainer checkpoints + our own final save) capped at 500MB/shard

    @dataclass
    class DataCollatorSpeechSeq2SeqWithPadding:
        processor: Any
        decoder_start_token_id: int

        def __call__(self, features: List[Dict[str, Union[List[int], "torch.Tensor"]]]) -> Dict[str, "torch.Tensor"]:
            input_features = [{"input_features": f["input_features"]} for f in features]
            batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
            label_features = [{"input_ids": f["labels"]} for f in features]
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
            labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
            if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
                labels = labels[:, 1:]
            batch["labels"] = labels
            return batch

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id if not args.lora else model.base_model.model.config.decoder_start_token_id,
    )

    cer_metric = evaluate.load("cer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"cer": cer_metric.compute(predictions=pred_str, references=label_str)}

    training_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=lr,
        warmup_steps=500,
        max_steps=max_steps,
        fp16=True,
        dataloader_num_workers=3,  # the collator runs on CPU; without workers the GPU can sit idle about half the time
        eval_strategy="steps",
        per_device_eval_batch_size=8 if args.lora else 2,
        predict_with_generate=True,
        generation_max_length=225,
        save_steps=args.save_steps,
        eval_steps=args.save_steps,
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        save_total_limit=1,
    )
    if args.no_selection:
        for k in ("per_device_eval_batch_size", "predict_with_generate", "generation_max_length",
                  "eval_steps", "load_best_model_at_end", "metric_for_best_model", "greater_is_better"):
            training_kwargs.pop(k)
        training_kwargs["eval_strategy"] = "no"
    if args.lora:
        training_kwargs.update(remove_unused_columns=False, label_names=["labels"])
    else:
        training_kwargs.update(gradient_checkpointing=True)

    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=processor.feature_extractor,
    )

    # Resume from a mid-training checkpoint if this output_dir already has one, e.g. when a
    # previous attempt at this exact run was interrupted. save_total_limit=1 means at most one
    # checkpoint-N dir exists; get_last_checkpoint picks the highest step and checks that it is
    # a complete checkpoint.
    from transformers.trainer_utils import get_last_checkpoint
    last_checkpoint = get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None
    if last_checkpoint is not None:
        print(f"resuming from checkpoint: {last_checkpoint}")

    result = trainer.train(resume_from_checkpoint=last_checkpoint)
    print(result)

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(os.path.join(args.output_dir, "final"))
    with open(os.path.join(args.output_dir, "train_result.txt"), "w") as f:
        f.write(str(result))

    # The Trainer's checkpoint-N dir includes the full optimizer state (~2-3x model size),
    # needed only to resume an interrupted run. Once the weights-only "final" save above
    # exists, remove it to save several GB per run.
    import glob
    for ckpt_dir in glob.glob(os.path.join(args.output_dir, "checkpoint-*")):
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    # also clean up the .map() cache now that training is done and it's no longer needed
    shutil.rmtree(map_cache_dir, ignore_errors=True)

    # .shuffle() (used for --data_fraction) also caches into the source dataset dir by default,
    # separately from the .map() cache above. Remove any cache-*.arrow files left there.
    # args.dataset_path is a list (nargs="+"), one entry per pooled corpus -- sweep each.
    for ds_path in args.dataset_path:
        if os.path.isdir(ds_path):
            for cache_file in glob.glob(os.path.join(ds_path, "**", "cache-*.arrow"), recursive=True):
                os.remove(cache_file)


if __name__ == "__main__":
    main()
