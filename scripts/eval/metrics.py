"""Shared CER/SER/BoTok-SWER/BERT-SWER/PER computation + bootstrap CI helper.

Uses the `tibetan_wer` package (the same one used by the original NICT-Tib1 benchmark) for SER,
BoTok-SWER and BERT-SWER, so results are comparable with that benchmark. CER uses jiwer.
The paper's tables are produced by score.py, which reuses this module's segmentation functions
and caches but counts edits itself (micro and macro from the same per-utterance counts).

PER (standardized phonological error rate; idea from Elie Roux, BDRC): Tibetan orthography has many homophones, so a
model may "understand" a word phonologically but spell it wrong (or vice versa write the
conventional spelling despite an atypical pronunciation).
Converting reference/hypothesis text to a phonological representation (Tournadre's Manual of
Standard Tibetan scheme, via the `bophono` package) before computing an edit-distance-based
error rate isolates phonological accuracy from pure orthographic/spelling accuracy. Note this
uses bophono's MST schema output as-is, which is closer to a phonemic/IPA rendering than a
maximally abstract "phonology only" representation (no such mode is exposed by the library's
public API as of 0.2.0) -- treated here as a reasonable proxy, not a claim of linguistic purity.
"""
import contextlib
import io
import json
import os
import numpy as np
import jiwer
from tibetan_wer.metrics import _botok_segment, _get_bert_nlp, _bert_segment, _aggregate, TSEK, ser as ser_metric
import bophono

# ---------------------------------------------------------------------------
# Persistent, global (not per-run) segmentation cache -- botok and BERT-UPOS
# segmentation are the slow, CPU-heavy steps of the scoring pipeline. Caching keyed by raw
# text content, shared
# across every script and every (corpus, model) pair, so identical text (e.g. shared
# reference transcriptions across models evaluated on the same corpus) is only ever
# segmented once, AND so the actual word-level segmentations themselves are preserved on
# disk for future analysis -- not just the derived WER numbers. Atomic writes (write to a
# temp file, then os.replace) so a crash mid-save can't leave a truncated/corrupt cache.
# ---------------------------------------------------------------------------
_CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "segmentation_cache")
_BOTOK_CACHE_PATH = os.path.join(_CACHE_DIR, "botok.json")
_BERT_CACHE_PATH = os.path.join(_CACHE_DIR, "bert.json")
_PHON_CACHE_PATH = os.path.join(_CACHE_DIR, "phon.json")

_botok_disk_cache = None
_bert_disk_cache = None
_phon_disk_cache = None
_phon_converter = None


def _load_cache(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(path, cache):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp, path)


def _botok_cache():
    global _botok_disk_cache
    if _botok_disk_cache is None:
        _botok_disk_cache = _load_cache(_BOTOK_CACHE_PATH)
    return _botok_disk_cache


def _bert_cache():
    global _bert_disk_cache
    if _bert_disk_cache is None:
        _bert_disk_cache = _load_cache(_BERT_CACHE_PATH)
    return _bert_disk_cache


def _phon_cache():
    global _phon_disk_cache
    if _phon_disk_cache is None:
        _phon_disk_cache = _load_cache(_PHON_CACHE_PATH)
    return _phon_disk_cache


def flush_segmentation_caches():
    """Persist the in-memory segmentation caches to disk. Call after each batch of new
    texts is segmented (once per (corpus,model) pair is the natural granularity) rather
    than only at process exit, so a crash mid-run doesn't lose already-computed
    segmentations -- these are the expensive part."""
    if _botok_disk_cache is not None:
        _save_cache(_BOTOK_CACHE_PATH, _botok_disk_cache)
    if _bert_disk_cache is not None:
        _save_cache(_BERT_CACHE_PATH, _bert_disk_cache)
    if _phon_disk_cache is not None:
        _save_cache(_PHON_CACHE_PATH, _phon_disk_cache)


def _get_phon_converter():
    global _phon_converter
    if _phon_converter is None:
        _phon_converter = bophono.UnicodeToApi(schema="MST")
    return _phon_converter


def _safe_phon_convert(text):
    """Converts tsek-separated Tibetan text to its phonological (MST/Tournadre) rendering,
    one syllable at a time. bophono's get_api() does NOT raise on a syllable it can't parse
    (e.g. a garbled ASR hypothesis with an invalid consonant cluster) -- it prints a warning
    and silently BREAKS out of its loop, returning only whatever it had already converted
    before the failure point (confirmed empirically: a single bad syllable mid-string drops
    everything after it, not just that syllable). Converting syllable-by-syllable instead of
    passing the whole utterance localizes any failure to just the one bad syllable (returns
    '' for that syllable only), matching the fallback pattern _safe_botok_segment already
    uses for botok's own failure mode. Joined with '.' to match bophono's own internal
    multi-syllable separator convention."""
    converter = _get_phon_converter()
    syllables = [s for s in text.split(TSEK) if s]
    phon_syllables = []
    with contextlib.redirect_stdout(io.StringIO()):  # silence bophono's "couldn't understand" prints
        for syl in syllables:
            try:
                phon_syllables.append(converter.get_api(syl))
            except Exception:
                phon_syllables.append("")
    return ".".join(phon_syllables)


def _segment_phon_cached(text):
    cache = _phon_cache()
    if text not in cache:
        cache[text] = _safe_phon_convert(text)
    return cache[text]


def _safe_botok_segment(text):
    """botok's char-category table doesn't cover every valid Tibetan Unicode codepoint --
    it raises an uncaught ValueError on U+0F98 (a rare subjoined letter), which does occur in
    real ASR output. Fall back to tsek-syllable splitting on
    any segmentation failure, matching the fallback pattern tibetan_wer's own bert_wer()
    already uses for BERT-UPOS failures -- a single garbled utterance shouldn't take down an
    entire batch of otherwise-good results."""
    try:
        return _botok_segment(text)
    except Exception:
        return [s for s in text.split(TSEK) if s]


def _segment_botok_cached(text):
    cache = _botok_cache()
    if text not in cache:
        cache[text] = _safe_botok_segment(text)
    return cache[text]


def _segment_bert_cached(text, nlp):
    cache = _bert_cache()
    if text not in cache:
        cache[text] = _bert_segment(text, nlp)
    return cache[text]


def compute_all_metrics(predictions, references, device=None):
    """Returns a dict with micro CER/SER/BoTok-SWER/BERT-SWER/PER for one (predictions, references) pair."""
    cer = jiwer.cer(references, predictions)
    ser_res = ser_metric(predictions, references)

    nlp = _get_bert_nlp(device)
    unique = set(predictions) | set(references)
    botok_cache = {t: _segment_botok_cached(t) for t in unique}
    bert_cache = {t: _segment_bert_cached(t, nlp) for t in unique}
    phon_cache = {t: _segment_phon_cached(t) for t in unique}
    flush_segmentation_caches()
    botok_pairs = [(botok_cache[ref], botok_cache[pred]) for pred, ref in zip(predictions, references)]
    bert_pairs = [(bert_cache[ref], bert_cache[pred]) for pred, ref in zip(predictions, references)]
    botok_res = _aggregate(botok_pairs)
    bert_res = _aggregate(bert_pairs)
    ref_phon = [phon_cache[r] for r in references]
    hyp_phon = [phon_cache[p] for p in predictions]
    per = jiwer.cer(ref_phon, hyp_phon)

    return {
        "cer": cer,
        "ser": ser_res["micro_ser"],
        "botok_swer": botok_res["micro_wer"],
        "bert_swer": bert_res["micro_wer"],
        "per": per,
        "n": len(predictions),
    }


def per_utterance_metrics(predictions, references, device=None):
    """Returns arrays of per-utterance CER/SER/BoTok-SWER/BERT-SWER/PER for bootstrap resampling."""
    nlp = _get_bert_nlp(device)
    n = len(predictions)
    cer_vals = np.zeros(n)
    ser_vals = np.zeros(n)
    botok_vals = np.zeros(n)
    bert_vals = np.zeros(n)
    per_vals = np.zeros(n)

    unique_texts = set(predictions) | set(references)
    botok_cache = {t: _segment_botok_cached(t) for t in unique_texts}
    bert_cache = {t: _segment_bert_cached(t, nlp) for t in unique_texts}
    phon_cache = {t: _segment_phon_cached(t) for t in unique_texts}
    flush_segmentation_caches()

    def _wer(ref_words, hyp_words):
        if not ref_words:
            return 0.0 if not hyp_words else 1.0
        return jiwer.wer(" ".join(ref_words), " ".join(hyp_words))

    for i, (pred, ref) in enumerate(zip(predictions, references)):
        cer_vals[i] = jiwer.cer(ref, pred) if ref else (0.0 if not pred else 1.0)
        ref_syl = [s for s in ref.split(TSEK) if s]
        pred_syl = [s for s in pred.split(TSEK) if s]
        ser_vals[i] = _wer(ref_syl, pred_syl)
        botok_vals[i] = _wer(botok_cache[ref], botok_cache[pred])
        bert_vals[i] = _wer(bert_cache[ref], bert_cache[pred])
        ref_phon = phon_cache[ref]
        hyp_phon = phon_cache[pred]
        per_vals[i] = jiwer.cer(ref_phon, hyp_phon) if ref_phon else (0.0 if not hyp_phon else 1.0)

    return {"cer": cer_vals, "ser": ser_vals, "botok_swer": botok_vals, "bert_swer": bert_vals, "per": per_vals}


def per_utterance_per(predictions, references):
    """Just the PER (phonological error rate) array, without touching botok/BERT-UPOS --
    lets callers backfill PER into an existing CER/SER/BoTok/BERT per-utterance cache without
    paying to recompute the much more expensive BERT-UPOS segmentation pass."""
    n = len(predictions)
    per_vals = np.zeros(n)
    unique_texts = set(predictions) | set(references)
    phon_cache = {t: _segment_phon_cached(t) for t in unique_texts}
    flush_segmentation_caches()
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        ref_phon = phon_cache[ref]
        hyp_phon = phon_cache[pred]
        per_vals[i] = jiwer.cer(ref_phon, hyp_phon) if ref_phon else (0.0 if not hyp_phon else 1.0)
    return per_vals


def bootstrap_ci(values, n_resamples=10000, seed=42, alpha=0.05):
    """Macro-averaged bootstrap 95% CI over per-utterance values (resample utterances with
    replacement, take the mean each time)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    n = len(values)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        means[i] = values[idx].mean()
    lo = np.percentile(means, 100 * alpha / 2)
    hi = np.percentile(means, 100 * (1 - alpha / 2))
    return {"mean": float(values.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}
