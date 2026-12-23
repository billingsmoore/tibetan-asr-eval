# Tibetan ASR evaluation across dialects and adaptation regimes

Code for the paper

> Jacob Moore and Sheng Li. *Evaluating Tibetan Speech Recognition Across Dialects and
> Adaptation Regimes: A Multi-Granularity Analysis.* IEEE Access, 2027, to appear.
> Paper: TODO (link)

The repository holds the data preparation, training, decoding and scoring code. It scores
ASR output with character error rate (CER), syllable error rate (SER), segmented word error
rates on two automatic word segmentations (BoTok-SWER, BERT-SWER) and a standardized
phonological error rate (PER). It covers four experiments: the NICT-Tib1 (Lhasa) reference
models, zero-shot transfer to five further corpus subsets, target-corpus adaptation, and a
LoRA rank-by-data ablation on Whisper Small.

## Data and models

- Evaluation release (corpus splits, data-sampling lists, hypotheses and per-utterance edit
  counts for every model): https://huggingface.co/datasets/billingsmoore/tibetan-asr-eval
- NICT-Tib1 as used here (train/test split of the original study):
  https://huggingface.co/datasets/billingsmoore/nict-tib1
- Models: see the model collection at https://huggingface.co/billingsmoore ("Tibetan ASR").
  The five NICT-Tib1 models used for zero-shot transfer are
  `billingsmoore/tibetan-asr-nict-tib1-{whisper-tiny,whisper-base,whisper-small,wav2vec2-base,hubert-base}`.
  Their test-set hypotheses are in
  https://huggingface.co/datasets/billingsmoore/tibetan-asr-nict-tib1-predictions.

Original corpora:

| Corpus | Source | Licence |
|---|---|---|
| NICT-Tib1 | [OpenSLR 158](https://www.openslr.org/158/) | CC BY 4.0 |
| TIBMD@MUC | [OpenSLR 124](https://www.openslr.org/124/) | CC BY-SA 4.0 |
| XBMU-AMDO31 | [OpenSLR 133](https://www.openslr.org/133/) | CC BY-SA 4.0 |

Please cite the original corpora when you use them.

## Install

Python 3.10+ and a CUDA GPU for training (the paper used a single 12 GB card). Scoring runs on
CPU.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The shell runners use `.venv/bin/python`; set `PYTHON=/path/to/python` to use another
interpreter. All scripts are run from the repository root. `run_track_b.sh` needs bash 4 or
later.

## Settings

As in Table 3 of the paper. No checkpoint is selected on validation or test data: every model
is evaluated with its final weights.

| | Whisper, full fine-tuning | Whisper Small, LoRA | Wav2Vec2 / HuBERT (CTC) |
|---|---|---|---|
| Initialization | openai/whisper-tiny, -base, -small | openai/whisper-small | facebook/wav2vec2-base, facebook/hubert-base-ls960 |
| Learning rate | 3.75e-5 / 2.5e-5 / 1.25e-5 (Tiny/Base/Small) | 1e-3, chosen from {1e-4, 3e-4, 1e-3} on two held-out training speakers | 1e-4 |
| Adapters | — | r ∈ {4, 8, 16, 32}, alpha = 2r, dropout 0.1; q, k, v, out, fc1, fc2 | — |
| Budget | adaptation: 4,000 steps; ablation: 4.24 epochs | 4.24 epochs | 4,000 steps |
| Batch | 2 per device × 8 accumulation = 16 | same | same |
| Schedule | AdamW defaults (Transformers 4.50.3), 500 warmup steps, linear decay | same | same |
| Precision | fp16, gradient checkpointing | fp16 | fp16, gradient checkpointing |
| Seed | 42 (shuffling, data-fraction sampling, dev-speaker selection) | same | same |
| Decoding | greedy, Tibetan language token, transcribe task, ≤ 444 new tokens, no repetition penalty | same | greedy, one utterance at a time |

## Reproducing the paper

### 1. Data preparation

Download and extract the two OpenSLR corpora under `data/`:

```bash
mkdir -p data/xbmu_amdo31 data/tibmd_muc
curl -L https://www.openslr.org/resources/133/xbmu_amdo31.tar.gz | tar xz -C data/xbmu_amdo31
for s in train dev test; do   # the archive nests one tarball per split
  t=data/xbmu_amdo31/xbmu_amdo31/data/wav/$s.tar.gz
  [ -f "$t" ] && tar xzf "$t" -C "$(dirname "$t")" && rm "$t"
done
curl -L https://www.openslr.org/resources/124/Tibetan_speech_data.tgz | tar xz -C data/tibmd_muc

python scripts/data_prep/xbmu_amdo31.py   # official speaker-disjoint split
python scripts/data_prep/tibmd_muc.py     # 85/15 speaker-disjoint split per subset (seed 42)
```

This writes `data/xbmu_amdo31/processed` and
`data/tibmd_muc/processed/{amdo,kham,utsang_lhasa,utsang_shigatse}`. Syllables are rejoined
with the tsek (་). The TIBMD@MUC row order follows the file-system walk order, so it can
differ between machines; the speaker split does not. To pair new results with the released
hypotheses, use the splits in the evaluation release.

NICT-Tib1 is loaded from the Hub (`billingsmoore/nict-tib1`). The MMS script reads a local copy:

```bash
python -c "from datasets import load_dataset; load_dataset('billingsmoore/nict-tib1').save_to_disk('data/nict_tib1')"
```

### 2. Zero-shot transfer (Experiment 2)

```bash
bash scripts/run_track_a.sh        # loops scripts/eval/run_zero_shot.py over 5 corpora x 5 models
```

Predictions: `results/predictions/track_a/<corpus>__<model>.json`.

### 3. Target-corpus adaptation (Experiment 3)

```bash
bash scripts/run_track_b.sh        # 25 training runs, then scripts/eval/run_track_b_eval.py
```

Models: `runs/track_b/<corpus>/<arch>/final`. Predictions: `results/predictions/track_b/`.

### 4. Rank-by-data ablation (Experiment 4)

```bash
bash scripts/run_rank_ablation.sh
```

This runs the LoRA learning-rate sweep on held-out training speakers
(`scripts/eval/run_lora_lr_sweep_eval.py`, result in `results/lora_lr_sweep.json`), the 16 LoRA
cells at the selected rate, full fine-tuning at 25/50/75/100% of the data, and then decodes the
NICT-Tib1 test set with `scripts/eval/run_rank_ablation_eval.py`. LoRA adapters are merged into
Whisper Small before decoding. Predictions: `results/predictions/rank_ablation/`.

### 5. MMS-1B-all baseline

```bash
python scripts/eval/run_mms_zero_shot.py   # all six test sets, facebook/mms-1b-all with the "bod" adapter
```

Clips longer than 40 s are decoded in 30 s pieces. Predictions: `results/predictions/mms_zero_shot/`.

### 6. Scoring

The NICT-Tib1 reference models (Experiment 1) were not retrained here. To score their
published hypotheses like any other cell, export them into the predictions directory:

```bash
python - <<'EOF'
import json, os
from datasets import load_dataset
ds = load_dataset("billingsmoore/tibetan-asr-nict-tib1-predictions", split="train")
os.makedirs("results/predictions/lhasa_reference", exist_ok=True)
for m in ["whisper-tiny", "whisper-base", "whisper-small", "wav2vec", "hubert"]:
    with open(f"results/predictions/lhasa_reference/{m}.json", "w") as f:
        json.dump({"predictions": ds[m], "references": ds["transcription"]}, f, ensure_ascii=False)
EOF
```

Then:

```bash
python scripts/eval/score.py
```

`score.py` scores every `results/predictions/<group>/<key>.json` and writes, to `results/scores/`:

- `tables.json`: micro and macro CER/SER/BoTok-SWER/BERT-SWER/PER per cell, with
  substitution/deletion/insertion counts and shares, runaway-output statistics, within-cell
  Pearson correlations of per-utterance scores, and the gap regression
  (BoTok-SWER − CER on rank, data and their interaction, 16 LoRA cells);
- `paired_tests.json`: paired micro bootstrap tests (10,000 utterance resamples, seed 42,
  diff = A − B, 95% percentile CI) for the comparisons discussed in the paper;
- `per_utterance/<cell>.npz`: per-utterance edit counts.

Micro = total edits / total reference units; macro = mean of per-utterance rates. Token lists
from the segmenters are aligned directly, without re-splitting on whitespace. Segmentations are
cached in `results/segmentation_cache/` (`--cache-dir` to change); the BERT-UPOS pass over all
texts is the slow step and resumes if interrupted.

To test any two cells scored on the same test set:

```bash
python scripts/eval/score.py --pair track_a/tibmd_amdo__wav2vec2_base track_a/tibmd_amdo__whisper_small
```

The released per-utterance hypotheses can be placed in `results/predictions/` and scored
the same way without retraining or decoding.

### 7. Figure 1

```bash
python scripts/eval/plot_rank_grid.py      # reads results/scores/tables.json, writes results/figures/rank_grid.pdf
```

## Repository layout

```
scripts/
  data_prep/   xbmu_amdo31.py, tibmd_muc.py
  train/       finetune_whisper.py (full fine-tuning and LoRA), finetune_ctc.py, shard_utils.py
  eval/        inference.py, metrics.py, score.py, plot_rank_grid.py,
               run_zero_shot.py, run_track_b_eval.py, run_rank_ablation_eval.py,
               run_lora_lr_sweep_eval.py, run_mms_zero_shot.py
  run_track_a.sh, run_track_b.sh, run_rank_ablation.sh
```

`run_*` evaluation scripts also write quick micro scores (`results/*_eval.json`,
`results/track_a_zero_shot.json`) computed with `metrics.compute_all_metrics`; the paper's
tables come from `score.py`.

## Citation

```bibtex
@article{moore2027tibetan,
  author  = {Moore, Jacob and Li, Sheng},
  title   = {Evaluating Tibetan Speech Recognition Across Dialects and Adaptation Regimes: A Multi-Granularity Analysis},
  journal = {IEEE Access},
  year    = {2027},
  note    = {To appear},
  volume  = {TODO},
  doi     = {TODO}
}
```

## Licence

Code: MIT (see `LICENSE`). The corpora keep their original licences (see above).
