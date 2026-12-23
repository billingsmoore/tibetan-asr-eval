"""Model-loading and batched greedy inference helpers for Whisper and CTC (Wav2Vec2/HuBERT)
models, shared by the zero-shot, adaptation and rank-ablation evaluation scripts.

device defaults to "cpu" so evaluation can run alongside GPU training without contending for
GPU memory; the evaluation scripts pass device="cuda".
"""
import json
import os
import torch


def load_whisper(repo_or_path, base_model_id, device="cpu"):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    processor = WhisperProcessor.from_pretrained(base_model_id, language="bo", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(repo_or_path).to(device)
    model.generation_config.language = "bo"
    model.generation_config.task = "transcribe"
    model.eval()
    return model, processor


def load_whisper_lora(adapter_path, base_model_id, device="cpu"):
    """For rank-ablation checkpoints saved with --lora (finetune_whisper.py): only the PEFT
    adapter (adapter_config.json + adapter_model.safetensors) is saved, not a full model, so
    load_whisper()'s plain from_pretrained() can't read it directly. Loads the same base
    checkpoint the adapter was trained against, applies the adapter, and merges it into the
    base weights so the returned model is a plain WhisperForConditionalGeneration -- same
    shape as load_whisper()'s return value, so transcribe_whisper() needs no changes.
    """
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from peft import PeftModel
    processor = WhisperProcessor.from_pretrained(base_model_id, language="bo", task="transcribe")
    base_model = WhisperForConditionalGeneration.from_pretrained(base_model_id)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload().to(device)
    model.generation_config.language = "bo"
    model.generation_config.task = "transcribe"
    model.eval()
    return model, processor


def _load_partial(checkpoint_path):
    if checkpoint_path and os.path.exists(checkpoint_path):
        with open(checkpoint_path, encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_partial(checkpoint_path, preds):
    tmp = checkpoint_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False)
    os.replace(tmp, checkpoint_path)


def transcribe_whisper(model, processor, audio_arrays, device="cpu", batch_size=8, max_new_tokens=444,
                        checkpoint_path=None):
    # Greedy decoding. max_new_tokens=444 is the most the 448-position decoder allows after the
    # 4 prompt tokens; a smaller limit (e.g. the training generation_max_length of 225) cuts
    # off many long NICT-Tib1 and MUC Lhasa/Shigatse transcripts. No repetition penalty is
    # applied, so a model caught in a repetition loop uses the whole budget on that utterance
    # and badly failing models decode slowly.
    #
    # checkpoint_path: some test sets are large (2000-4000+ utterances, e.g. XBMU-AMDO31,
    # MUC Amdo/Lhasa) and one Whisper pass over them can take hours on CPU. If given, the
    # predictions are saved to this path after every batch (atomic replace) and a later call
    # resumes from it, so an interruption only costs the current batch.
    preds = _load_partial(checkpoint_path)
    start_idx = len(preds)
    if start_idx:
        print(f"[resume] {start_idx}/{len(audio_arrays)} predictions already cached at {checkpoint_path}")
    for i in range(start_idx, len(audio_arrays), batch_size):
        batch = audio_arrays[i:i + batch_size]
        inputs = processor(batch, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            ids = model.generate(inputs, max_new_tokens=max_new_tokens)
        preds.extend(processor.batch_decode(ids, skip_special_tokens=True))
        if checkpoint_path:
            _save_partial(checkpoint_path, preds)
        if str(device) == "mps":
            del ids, inputs
            torch.mps.empty_cache()  # otherwise the MPS cache grows batch after batch until OOM
    return preds


def load_ctc(repo_or_path, device="cpu"):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer
    # Wav2Vec2Processor.from_pretrained can choke on some pushed processor_config.json
    # variants (TypeError: multiple values for 'feature_extractor'); load the two halves
    # separately and compose them instead, which is more robust. Some pushed repos (e.g.
    # the hubert one) are also missing preprocessor_config.json entirely -- fall back to the
    # exact config used at training time (finetune_ctc.py) in that case.
    try:
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(repo_or_path)
    except OSError:
        feature_extractor = Wav2Vec2FeatureExtractor(
            feature_size=1, sampling_rate=16000, padding_value=0.0,
            do_normalize=True, return_attention_mask=False,
        )
    tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(repo_or_path)
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    model = Wav2Vec2ForCTC.from_pretrained(repo_or_path).to(device)
    model.eval()
    return model, processor


def transcribe_ctc(model, processor, audio_arrays, device="cpu", batch_size=None, checkpoint_path=None):
    # Unlike Whisper (always a fixed 30s log-mel window regardless of audio length), CTC
    # processes raw waveform directly and pads every utterance in a batch to the batch's
    # longest, so one long clip inflates the whole batch's memory. On GPU this isn't just
    # slow, it can run out of memory: batch_size=4 needed an 8.3 GiB allocation on a 12GB card
    # for MUC Lhasa. Default to batch_size=1 on GPU, which also means no padding enters the
    # input; CPU keeps batching (4) since it is less memory-constrained.
    if batch_size is None:
        batch_size = 1 if str(device).startswith("cuda") else 4
    # The training vocab maps the tsek character (་) to the CTC word-delimiter token, and
    # Wav2Vec2CTCTokenizer.decode() renders the word-delimiter as a literal space in the
    # output string (not as ་). Replace it back, as the original NICT-Tib1 benchmark's
    # postprocessing does (`.replace(' ', '་')`) -- without this, CER/SER/SWER would be computed
    # on text that does not use the corpus's own syllable delimiter.
    #
    # checkpoint_path: see transcribe_whisper's identical parameter -- same resumability need
    # applies here for the largest test sets, even though CTC's single forward pass is much
    # faster than Whisper's autoregressive generate().
    preds = _load_partial(checkpoint_path)
    start_idx = len(preds)
    if start_idx:
        print(f"[resume] {start_idx}/{len(audio_arrays)} predictions already cached at {checkpoint_path}")
    for i in range(start_idx, len(audio_arrays), batch_size):
        batch = audio_arrays[i:i + batch_size]
        inputs = processor(batch, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(device)
        with torch.no_grad():
            logits = model(input_values).logits
        pred_ids = torch.argmax(logits, dim=-1)
        batch_preds = processor.batch_decode(pred_ids)
        preds.extend([p.replace(" ", "་") for p in batch_preds])
        if checkpoint_path:
            _save_partial(checkpoint_path, preds)
    return preds


def load_audio_arrays(dataset_split, audio_col="audio"):
    """dataset_split must already be cast_column(audio_col, Audio(sampling_rate=16000))."""
    return [row["array"] for row in dataset_split[audio_col]]
