"""Score saved ASR predictions at character, syllable, word and phonological level.

Computes micro/macro CER, SER, BoTok-SWER, BERT-SWER and PER, error breakdowns, per-cell
correlations, paired bootstrap tests and the gap regression.

Every number in the paper's result tables is computed by this script from the per-utterance
hypotheses, with micro and macro aggregates taken from the same per-utterance edit counts.

Inputs
  <predictions>/<group>/<key>.json     {"predictions": [...], "references": [...]}
      One file is one "cell" (one model on one test set). Its cell id is "<group>/<key>",
      e.g. track_a/xbmu_amdo31__whisper_small. The evaluation scripts write
      track_a/ (zero-shot transfer), track_b/ (target-corpus adaptation),
      rank_ablation/ (rank-by-data grid) and mms_zero_shot/ (MMS-1B-all).
      The NICT-Tib1 reference models' predictions (dataset
      billingsmoore/tibetan-asr-nict-tib1-predictions) are scored the same way once exported
      to lhasa_reference/<model>.json (see the README). Files ending in .partial.json are skipped.

Units and conventions (segmentation functions and caches from metrics.py)
  char   characters of s.strip()                      (what jiwer.cer uses)
  syl    [x for x in s.split(TSEK) if x]               (tibetan_wer 1.1.x ser)
  botok  _segment_botok_cached(s)                      (botok via tibetan_wer, cached)
  bert   _segment_bert_cached(s, nlp)                  (KoichiYasuoka/tibetan-bert-base-upos)
  phon   characters of _segment_phon_cached(s).strip() (bophono MST, standardized PER)
  Edit operations come from rapidfuzz Levenshtein.editops on the token lists, so tokens that
  contain spaces stay single tokens (as in tibetan_wer's micro SER/SWER); token lists are never
  re-split on whitespace. The total edit count is the Levenshtein distance; the S/D/I split is
  rapidfuzz's (the same backend jiwer uses).
  micro = sum(edits) / sum(reference units); macro = mean over utterances with a non-empty
  reference of edits_i / N_i.
  Runaway: len(hypothesis) > 2 * len(reference) in characters.

Outputs (in --out, default results/scores/)
  per_utterance/<cell>.npz   per-utterance counts: for each unit u in char, syl, botok, bert,
                             phon: u_S, u_D, u_I, u_H, u_N; plus hyp_chars, ref_chars, runaway
                             and a fingerprint of the cell's texts (a cell whose texts change
                             is recounted)
  tables.json                per-cell micro/macro, counts, S/D/I shares, runaway statistics,
                             per-cell Pearson correlations, gap regression
  paired_tests.json          paired micro bootstrap tests

Usage
  python scripts/eval/score.py                                   # every cell + the paper's comparisons
  python scripts/eval/score.py --pair track_a/tibmd_amdo__wav2vec2_base track_a/tibmd_amdo__whisper_small
  python scripts/eval/score.py --segment-only                    # only fill the segmentation cache
  The BERT-UPOS segmentation of all unique texts (~160k for the full study) is the slow step,
  about 40 minutes on an 8-core CPU. It is cached in --cache-dir and flushed every few thousand
  texts, so an interrupted run resumes where it stopped.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402  (segmentation functions and caches)
from tibetan_wer.metrics import TSEK  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

UNITS = ["char", "syl", "botok", "bert", "phon"]
METRIC_OF_UNIT = {"char": "cer", "syl": "ser", "botok": "botok_swer", "bert": "bert_swer", "phon": "per"}
UNIT_OF_METRIC = {v: k for k, v in METRIC_OF_UNIT.items()}
METRICS = ["cer", "ser", "botok_swer", "bert_swer", "per"]

CORPORA = ["xbmu_amdo31", "tibmd_amdo", "tibmd_kham", "tibmd_utsang_lhasa", "tibmd_utsang_shigatse"]
CORPUS_NAME = {"xbmu_amdo31": "XBMU Amdo", "tibmd_amdo": "MUC Amdo", "tibmd_kham": "MUC Kham",
               "tibmd_utsang_lhasa": "MUC Lhasa", "tibmd_utsang_shigatse": "MUC Shigatse"}
ARCHS = ["whisper_tiny", "whisper_base", "whisper_small", "wav2vec2_base", "hubert_base"]
ARCH_NAME = {"whisper_tiny": "W-Tiny", "whisper_base": "W-Base", "whisper_small": "W-Small",
             "wav2vec2_base": "Wav2Vec2", "hubert_base": "HuBERT"}
# These two adaptation runs produced empty output. They are reported as failed runs and
# excluded from the paired tests.
FAILED = {"track_b/tibmd_kham__hubert_base", "track_b/tibmd_utsang_lhasa__hubert_base"}

N_BOOT, SEED = 10_000, 42


# --------------------------------------------------------------------------- loading
def _read(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return [x or "" for x in d["predictions"]], [x or "" for x in d["references"]]


def load_cells(pred_dir, only=None):
    """Returns {cell_id: (predictions, references)} for every <pred_dir>/<group>/<key>.json.
    only: optional set of cell ids to load (the others are ignored)."""
    mms = "mms_zero_shot/nict_tib1__mms_1b_all"
    load = None if only is None else set(only) | ({mms} if f"{mms}_noshad" in only else set())
    cells = {}
    for path in sorted(glob.glob(os.path.join(pred_dir, "**", "*.json"), recursive=True)):
        if path.endswith(".partial.json"):
            continue
        cid = os.path.relpath(path, pred_dir)[: -len(".json")].replace(os.sep, "/")
        if load is not None and cid not in load:
            continue
        cells[cid] = _read(path)
    # MMS emits no shad; the NICT-Tib1 references end with one. A shad-stripped copy of the
    # MMS NICT-Tib1 cell is added for reference.
    if mms in cells and (only is None or f"{mms}_noshad" in only):
        strip = lambda t: re.sub(r"\s+", " ", t.replace("\u0f0d", "").replace("\u0f0e", "")).strip()
        p, r = cells[mms]
        cells[f"{mms}_noshad"] = ([strip(x) for x in p], [strip(x) for x in r])
        if only is not None and mms not in only:
            del cells[mms]
    if only is not None:
        missing = sorted(set(only) - set(cells))
        if missing:
            sys.exit(f"[error] no predictions found in {pred_dir} for: {', '.join(missing)}")
    return cells


# --------------------------------------------------------------------------- segmentation
def segment_all(cells, device):
    texts = sorted({t for p, r in cells.values() for t in (*p, *r)})
    bo, be, ph = M._botok_cache(), M._bert_cache(), M._phon_cache()
    todo = [t for t in texts if t not in bo or t not in be or t not in ph]
    print(f"[segment] {len(texts)} unique texts, {len(todo)} not yet cached", flush=True)
    if not todo:
        return
    nlp = M._get_bert_nlp(device)
    t0, last_flush = time.time(), time.time()
    for i, t in enumerate(todo, 1):
        M._segment_botok_cached(t)
        M._segment_phon_cached(t)
        M._segment_bert_cached(t, nlp)
        if i % 5000 == 0 or time.time() - last_flush > 600 or i == len(todo):
            M.flush_segmentation_caches()
            last_flush = time.time()
            rate = i / (time.time() - t0)
            print(f"[segment] {i}/{len(todo)}  {rate:.1f} texts/s  eta {(len(todo) - i) / rate / 60:.0f} min",
                  flush=True)


def units_of(text):
    s = text.strip()
    return {
        "char": list(s),
        "syl": [x for x in text.split(TSEK) if x],
        "botok": M._botok_cache()[text],
        "bert": M._bert_cache()[text],
        "phon": list(M._phon_cache()[text].strip()),
    }


# --------------------------------------------------------------------------- counts
def sdi(ref, hyp):
    S = D = I = 0
    for op in Levenshtein.editops(ref, hyp):
        if op.tag == "replace":
            S += 1
        elif op.tag == "delete":
            D += 1
        else:
            I += 1
    return S, D, I, len(ref) - S - D, len(ref)


def cell_counts(preds, refs):
    n = len(preds)
    out = {f"{u}_{c}": np.zeros(n, dtype=np.int32) for u in UNITS for c in "SDIHN"}
    out["hyp_chars"] = np.array([len(p) for p in preds], dtype=np.int32)
    out["ref_chars"] = np.array([len(r) for r in refs], dtype=np.int32)
    out["runaway"] = out["hyp_chars"] > 2 * out["ref_chars"]
    ucache = {}
    for i, (p, r) in enumerate(zip(preds, refs)):
        up = ucache.get(p) or ucache.setdefault(p, units_of(p))
        ur = ucache.get(r) or ucache.setdefault(r, units_of(r))
        for u in UNITS:
            S, D, I, H, N = sdi(ur[u], up[u])
            for c, v in zip("SDIHN", (S, D, I, H, N)):
                out[f"{u}_{c}"][i] = v
    return out


def get_counts(cells, pu_dir, force):
    counts = {}
    for cid, (p, r) in cells.items():
        path = os.path.join(pu_dir, f"{cid}.npz")
        # The cache is keyed by cell name, so it also stores a fingerprint of the cell's texts:
        # re-decoded predictions (or a re-ordered test set) under the same name are recounted.
        fp = np.frombuffer(hashlib.sha1(json.dumps([p, r], ensure_ascii=False).encode()).digest(), np.uint8)
        if os.path.exists(path) and not force:
            d = dict(np.load(path))
            if all(f"{u}_N" in d for u in UNITS) and np.array_equal(d.get("fingerprint", np.zeros(0)), fp):
                d.pop("fingerprint")
                counts[cid] = d
                continue
        t = time.time()
        c = cell_counts(p, r)
        c["fingerprint"] = fp
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, **c)
        c.pop("fingerprint")
        counts[cid] = c
        print(f"[counts] {cid} n={len(p)} {time.time() - t:.1f}s", flush=True)
    return counts


def edits(c, u):
    return c[f"{u}_S"] + c[f"{u}_D"] + c[f"{u}_I"]


def per_utt_rates(c):
    """edits_i / N_i; an empty reference gives 0 (empty hypothesis) or 1, as metrics.py does."""
    r = {}
    for u in UNITS:
        e, N = edits(c, u).astype(float), c[f"{u}_N"].astype(float)
        r[METRIC_OF_UNIT[u]] = np.where(N > 0, e / np.maximum(N, 1), (e > 0).astype(float))
    return r


def summarize(c):
    s = {"n": int(len(c["char_N"]))}
    rates = per_utt_rates(c)
    for u in UNITS:
        m = METRIC_OF_UNIT[u]
        S, D, I, H, N = (int(c[f"{u}_{k}"].sum()) for k in "SDIHN")
        E = S + D + I
        s[m] = {"micro": E / N, "macro": float(rates[m][c[f"{u}_N"] > 0].mean()),
                "S": S, "D": D, "I": I, "H": H, "N": N,
                "S_share": S / E if E else None, "D_share": D / E if E else None,
                "I_share": I / E if E else None}
    ce = edits(c, "char")
    run = c["runaway"].astype(bool)
    s["runaway"] = {"count": int(run.sum()), "rate": float(run.mean()),
                    "char_edit_share": float(ce[run].sum() / ce.sum()) if ce.sum() else None,
                    "cer_micro_excl": float(ce[~run].sum() / c["char_N"][~run].sum()) if (~run).any() else None}
    s["empty_hyp"] = int((c["hyp_chars"] == 0).sum())
    return s


# --------------------------------------------------------------------------- correlations
def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


CORR_PAIRS = [("cer", "ser"), ("cer", "botok_swer"), ("cer", "bert_swer"), ("ser", "botok_swer"),
              ("ser", "bert_swer"), ("botok_swer", "bert_swer"), ("cer", "per")]


def cell_correlations(c):
    """Within-cell Pearson correlations of per-utterance rates."""
    r = per_utt_rates(c)
    return {f"r_{a}_{b}": pearson(r[a], r[b]) for a, b in CORR_PAIRS}


# --------------------------------------------------------------------------- bootstrap
_W = {}


def boot_weights(n):
    """N_BOOT x n resample-count matrix (uint8), seed 42, utterances drawn with replacement.
    Shared by every comparison on a test set of size n, so all tests are paired."""
    if n not in _W:
        rng = np.random.default_rng(SEED)
        W = np.zeros((N_BOOT, n), dtype=np.uint8)
        for s in range(0, N_BOOT, 500):
            idx = rng.integers(0, n, size=(min(500, N_BOOT - s), n))
            rows = np.arange(idx.shape[0])[:, None] * n
            W[s: s + idx.shape[0]] = np.bincount((idx + rows).ravel(), minlength=idx.size).reshape(idx.shape)
        _W[n] = W
    return _W[n]


def paired_micro(cA, cB, metric):
    """Micro(A) - Micro(B) with a paired bootstrap CI (each resample: sum edits / sum N)."""
    u = UNIT_OF_METRIC[metric]
    eA, eB = edits(cA, u).astype(float), edits(cB, u).astype(float)
    NA, NB = cA[f"{u}_N"].astype(float), cB[f"{u}_N"].astype(float)
    W = boot_weights(len(eA))
    V = np.stack([eA, eB, NA, NB], 1)
    sums = np.vstack([W[s: s + 1000].astype(float) @ V for s in range(0, N_BOOT, 1000)])
    diffs = sums[:, 0] / sums[:, 2] - sums[:, 1] / sums[:, 3]
    point = eA.sum() / NA.sum() - eB.sum() / NB.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"a": float(eA.sum() / NA.sum()), "b": float(eB.sum() / NB.sum()), "diff": float(point),
            "ci_lo": float(lo), "ci_hi": float(hi), "excludes_0": bool(lo > 0 or hi < 0), "p_boot": float(p)}


def claims():
    """The model comparisons discussed in the paper's Results section.
    Each: (id, description, expected sign of A - B, A cell, B cell, metrics).
    A two-character sign gives the expected sign per metric."""
    A, B = "track_a", "track_b"
    W2, WS = "wav2vec2_base", "whisper_small"
    C = []
    # NICT-Tib1 reference models
    C.append(("nict.w2v2_vs_ws.cer", "NICT-Tib1: Wav2Vec2 lower CER than W-Small", "<",
              "lhasa_reference/wav2vec", "lhasa_reference/whisper-small", ["cer"]))
    C.append(("nict.w2v2_vs_ws.word", "NICT-Tib1: Wav2Vec2 (lowest CER) not lowest SER/SWER", ">",
              "lhasa_reference/wav2vec", "lhasa_reference/whisper-small", ["ser", "botok_swer", "bert_swer"]))
    # Zero-shot transfer
    for corpus, rest in (("xbmu_amdo31", ["ser", "botok_swer"]), ("tibmd_amdo", ["ser", "botok_swer", "bert_swer"]),
                         ("tibmd_utsang_lhasa", ["ser", "botok_swer", "bert_swer"]),
                         ("tibmd_utsang_shigatse", ["botok_swer"])):
        C.append((f"transfer.{corpus}.cer", f"Transfer, {CORPUS_NAME[corpus]}: Wav2Vec2 lower CER than W-Small", "<",
                  f"{A}/{corpus}__{W2}", f"{A}/{corpus}__{WS}", ["cer"]))
        C.append((f"transfer.{corpus}.word", f"Transfer, {CORPUS_NAME[corpus]}: W-Small lower {'/'.join(rest)} than Wav2Vec2",
                  ">", f"{A}/{corpus}__{W2}", f"{A}/{corpus}__{WS}", rest))
    C.append(("transfer.tibmd_amdo.lowest", "Transfer, MUC Amdo: Wav2Vec2 lower CER than HuBERT (runner-up)", "<",
              f"{A}/tibmd_amdo__{W2}", f"{A}/tibmd_amdo__hubert_base", ["cer"]))
    # MMS-1B-all external zero-shot reference (pairs whose rows do not line up are skipped)
    MM = "mms_zero_shot"
    for ref_cell, tag in (("lhasa_reference/wav2vec", W2), ("lhasa_reference/whisper-small", WS)):
        C.append((f"mms.nict_tib1.{tag}", f"NICT-Tib1: MMS higher on all four scores than {tag}", ">",
                  f"{MM}/nict_tib1__mms_1b_all", ref_cell, ["cer", "ser", "botok_swer", "bert_swer"]))
    for corpus in CORPORA:
        for arch in (W2, WS):
            C.append((f"mms.{corpus}.{arch}", f"Transfer, {CORPUS_NAME[corpus]}: MMS lower on all four scores than {ARCH_NAME[arch]}",
                      "<", f"{MM}/{corpus}__mms_1b_all", f"{A}/{corpus}__{arch}", ["cer", "ser", "botok_swer", "bert_swer"]))
    # Target-corpus adaptation
    for corpus in ("xbmu_amdo31", "tibmd_amdo"):
        for arch in ARCHS:
            C.append((f"adapt.{corpus}.{arch}", f"{CORPUS_NAME[corpus]}: adaptation improves all four scores, {ARCH_NAME[arch]}",
                      "<", f"{B}/{corpus}__{arch}", f"{A}/{corpus}__{arch}", ["cer", "ser", "botok_swer", "bert_swer"]))
    for corpus in ("xbmu_amdo31", "tibmd_amdo", "tibmd_utsang_lhasa", "tibmd_utsang_shigatse"):
        C.append((f"adapt.{corpus}.ws_vs_w2v2", f"Adapted, {CORPUS_NAME[corpus]}: W-Small lower than Wav2Vec2", ">",
                  f"{B}/{corpus}__{W2}", f"{B}/{corpus}__{WS}", ["cer", "ser", "botok_swer", "bert_swer"]))
    C.append(("adapt.tibmd_kham.w2v2_vs_ws", "Adapted, MUC Kham: Wav2Vec2 lower than W-Small", "<",
              f"{B}/tibmd_kham__{W2}", f"{B}/tibmd_kham__{WS}", ["cer", "ser", "botok_swer", "bert_swer"]))
    for arch in ARCHS[:4]:
        C.append((f"adapt.kham.{arch}", f"MUC Kham, {ARCH_NAME[arch]}: CER higher after adaptation, BoTok-SWER lower", "><",
                  f"{B}/tibmd_kham__{arch}", f"{A}/tibmd_kham__{arch}", ["cer", "botok_swer"]))
    # Rank-by-data ablation
    R = "rank_ablation"
    for f in (25, 50, 75, 100):
        C.append((f"ablation.r32_vs_ft.{f}", f"{f}% data: LoRA rank 32 lower than full FT", "<",
                  f"{R}/r32_frac{f}", f"{R}/fullft_frac{f}", METRICS))
        C.append((f"ablation.r4_vs_ft.{f}", f"{f}% data: LoRA rank 4 lower than full FT", "<",
                  f"{R}/r4_frac{f}", f"{R}/fullft_frac{f}", METRICS))
    C.append(("ablation.ft_75_100", "Full FT improves from 75% to 100% data", ">",
              f"{R}/fullft_frac75", f"{R}/fullft_frac100", METRICS))
    C.append(("ablation.rank_full", "100% data: rank 4 -> 32 lowers SER, BoTok-SWER, CER", ">",
              f"{R}/r4_frac100", f"{R}/r32_frac100", ["cer", "ser", "botok_swer"]))
    C.append(("ablation.data_r32", "Rank 32: 25% -> 100% data lowers CER and BoTok-SWER", ">",
              f"{R}/r32_frac25", f"{R}/r32_frac100", ["cer", "botok_swer"]))
    C.append(("ablation.r8_cer", "Rank 8: CER improves with data (25% vs 100%)", ">",
              f"{R}/r8_frac25", f"{R}/r8_frac100", ["cer"]))
    C.append(("ablation.r8_cer_75", "Rank 8: CER improves with data (75% vs 100%)", ">",
              f"{R}/r8_frac75", f"{R}/r8_frac100", ["cer"]))
    C.append(("ablation.r8_botok50", "Rank 8: BoTok-SWER at 50% vs 100% data", "<",
              f"{R}/r8_frac50", f"{R}/r8_frac100", ["botok_swer"]))
    C.append(("ablation.r8_botok50_75", "Rank 8: BoTok-SWER at 50% vs 75% data", "<",
              f"{R}/r8_frac50", f"{R}/r8_frac75", ["botok_swer"]))
    C.append(("ablation.ft_25_50", "Full FT improves from 25% to 50% data", ">",
              f"{R}/fullft_frac25", f"{R}/fullft_frac50", METRICS))
    C.append(("ablation.ft_50_75", "Full FT improves from 50% to 75% data", ">",
              f"{R}/fullft_frac50", f"{R}/fullft_frac75", METRICS))
    return C


def run_paired(comparisons, counts, refs):
    """comparisons: list of (id, text, sign, A, B, metrics); sign None = no expected direction.
    refs: {cell_id: references}. A pair whose references differ row by row (different test set
    or row order) is skipped with a warning instead of being tested on misaligned utterances."""
    out = []
    for cid, text, sign, a, b, mets in comparisons:
        if a in FAILED or b in FAILED:
            print(f"[paired skip] {cid}: failed run involved")
            continue
        if a not in counts or b not in counts:
            print(f"[paired skip] {cid}: missing {a if a not in counts else b}")
            continue
        if refs.get(a) != refs.get(b):
            print(f"[paired skip] {cid}: references of {a} and {b} are not row-aligned")
            continue
        for k, m in enumerate(mets):
            r = paired_micro(counts[a], counts[b], m)
            r.update({"id": cid, "text": text, "A": a, "B": b, "metric": m})
            if sign is not None:
                s = sign if len(sign) == 1 else sign[k]
                r["expected"] = f"A {s} B"
                r["direction_holds"] = bool((r["diff"] < 0) if s == "<" else (r["diff"] > 0))
                r["supported"] = bool(r["direction_holds"] and r["excludes_0"])
            out.append(r)
    return out


# --------------------------------------------------------------------------- gap regression
def gap_regression(summ):
    """OLS of G = BoTok-SWER - CER (micro) on rank, data %, and their interaction over the 16
    LoRA cells. Returns None if any of the 16 cells is missing."""
    from scipy import stats
    rows = []
    for r in (4, 8, 16, 32):
        for f in (25, 50, 75, 100):
            s = summ.get(f"rank_ablation/r{r}_frac{f}")
            if s is None:
                return None
            rows.append((r, f, s["botok_swer"]["micro"] - s["cer"]["micro"]))
    r_, f_, g = (np.array(x, float) for x in zip(*rows))
    X = np.column_stack([np.ones_like(r_), r_, f_, r_ * f_])
    beta, *_ = np.linalg.lstsq(X, g, rcond=None)
    resid = g - X @ beta
    dof = len(g) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    p = 2 * stats.t.sf(np.abs(beta / se), dof)
    r2 = 1 - resid @ resid / ((g - g.mean()) @ (g - g.mean()))
    names = ["intercept", "rank", "data", "rank_x_data"]
    return {"coef": dict(zip(names, beta.tolist())), "se": dict(zip(names, se.tolist())),
            "p": dict(zip(names, p.tolist())), "r2": float(r2), "n": len(g)}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring for units, conventions and outputs.")
    ap.add_argument("--predictions", default=os.path.join(ROOT, "results", "predictions"),
                    help="directory of <group>/<key>.json prediction files (default: results/predictions)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "scores"),
                    help="output directory (default: results/scores)")
    ap.add_argument("--cache-dir", default=None,
                    help="segmentation cache directory (default: metrics.py's results/segmentation_cache)")
    ap.add_argument("--device", default="-1", help="BERT-UPOS device (-1 = CPU, 0 = first GPU, 'mps')")
    ap.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"),
                    help="paired bootstrap test of cell A against cell B (diff = A - B); repeatable. "
                         "With --pair only the named cells are scored and the paper's comparison "
                         "list and gap regression are skipped.")
    ap.add_argument("--metrics", nargs="+", default=METRICS, choices=METRICS,
                    help="metrics for --pair tests (default: all five)")
    ap.add_argument("--segment-only", action="store_true", help="only fill the segmentation cache")
    ap.add_argument("--force-counts", action="store_true", help="recount every cell, ignoring cached npz files")
    args = ap.parse_args()
    device = int(args.device) if args.device.lstrip("-").isdigit() else args.device

    if args.cache_dir:
        M._BOTOK_CACHE_PATH = os.path.join(args.cache_dir, "botok.json")
        M._BERT_CACHE_PATH = os.path.join(args.cache_dir, "bert.json")
        M._PHON_CACHE_PATH = os.path.join(args.cache_dir, "phon.json")

    only = {c for pair in args.pair for c in pair} if args.pair else None
    cells = load_cells(args.predictions, only)
    if not cells:
        sys.exit(f"[error] no prediction files found under {args.predictions}")
    print(f"[cells] {len(cells)}", flush=True)
    segment_all(cells, device)
    if args.segment_only:
        return
    counts = get_counts(cells, os.path.join(args.out, "per_utterance"), args.force_counts)
    summ = {cid: summarize(c) for cid, c in counts.items()}
    corr = {cid: cell_correlations(c) for cid, c in counts.items()}
    refs = {k: v[1] for k, v in cells.items()}

    if args.pair:
        comparisons = [(f"{a} vs {b}", f"{a} - {b}", None, a, b, args.metrics) for a, b in args.pair]
        gap = None
    else:
        comparisons = claims()
        gap = gap_regression(summ)
    paired = run_paired(comparisons, counts, refs)

    os.makedirs(args.out, exist_ok=True)
    tables = {"conventions": __doc__.split("Units and conventions")[1].split("Outputs")[0].strip(),
              "failed_runs": sorted(FAILED), "cells": summ, "correlations": corr, "gap_regression": gap}
    with open(os.path.join(args.out, "tables.json"), "w", encoding="utf-8") as f:
        json.dump(tables, f, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out, "paired_tests.json"), "w", encoding="utf-8") as f:
        json.dump({"method": f"paired utterance bootstrap, {N_BOOT} resamples, seed {SEED}, micro recomputed per "
                             "resample (sum edits / sum reference units); diff = A - B; 95% percentile CI",
                   "tests": paired}, f, indent=1, ensure_ascii=False)

    if args.pair:
        for t in paired:
            print(f"{t['id']}  {t['metric']:<10} A {t['a']:.4f}  B {t['b']:.4f}  diff {t['diff']:+.4f}  "
                  f"95% CI [{t['ci_lo']:+.4f}, {t['ci_hi']:+.4f}]  p {t['p_boot']:.4f}")
    else:
        sup = [t for t in paired if t.get("supported")]
        print(f"[paired] {len(sup)}/{len(paired)} comparison-metric tests in the expected direction with a 95% CI "
              "excluding 0")
    print(f"[done] {os.path.join(args.out, 'tables.json')}, {os.path.join(args.out, 'paired_tests.json')}")


if __name__ == "__main__":
    main()
