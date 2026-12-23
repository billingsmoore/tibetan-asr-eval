"""Build speaker-disjoint HF datasets for each dialect subset of TIBMD@MUC (OpenSLR SLR124).

Layout on disk (after extraction):
  data/tibmd_muc/Tibetan mutil-dialect data/<Dialect Group>/<Sub-dialect>/Speaker <N>/<Task>/text.txt
  data/tibmd_muc/Tibetan mutil-dialect data/<Dialect Group>/<Sub-dialect>/Speaker <N>/<Task>/wav/*.wav

Dialect Group in {"Amdo Dialect", "Kham Dialect", "Ü-Tsang Dialect"}, Task in {"Reading", "Spoken"}
(Kham has Reading only). Speaker numbers are globally unique across all three groups (verified:
Ü-Tsang 1-52, Kham 53-64, Amdo 65-87 — no overlap), so "speaker_id" = the bare number is safe.

text.txt lines are "<uid> <syllables space-separated>" (not tsek-delimited, like XBMU-AMDO31) —
rejoined with tsek (་) for CER/SER/SWER consistency with the rest of the study.

No official train/test split is provided for this corpus (unlike XBMU-AMDO31), so we build our
own speaker-disjoint 85/15 split per dialect group (sklearn train_test_split over the sorted
unique speaker ids, test_size=0.15, random_state=42).

Output: one HF DatasetDict per subset at
data/tibmd_muc/processed/{amdo,kham,utsang_lhasa,utsang_shigatse}/, with an "audio" column
holding plain file paths (NOT cast to Audio() -- see the note in xbmu_amdo31.py: casting before
save_to_disk embeds the audio bytes and duplicates storage).
"""
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "tibmd_muc", "Tibetan mutil-dialect data")
TSEK = "་"

GROUPS = {
    "amdo": "Amdo Dialect",
    "kham": "Kham Dialect",
    # "Ü-Tsang Dialect" is not a single dialect: it splits into two named sub-dialects in this
    # corpus, "Lhasa dialect" (48 speakers, ~30k utterances -- the same dialect as NICT-Tib1,
    # making this a genuine second independent Lhasa corpus) and "Shigatse dialect" (only 4
    # speakers, ~10.7k utterances -- a distinct, closely related Central Tibetan variety, too
    # speaker-thin for a reliable train/test split but processed separately for completeness).
    # They are kept as separate subsets: merging Lhasa with a different sub-dialect would blur
    # the dialect comparison.
    "utsang_lhasa": os.path.join("Ü-Tsang Dialect", "Lhasa dialect"),
    "utsang_shigatse": os.path.join("Ü-Tsang Dialect", "Shigatse dialect"),
}


def _speaker_id_from_path(path):
    m = re.search(r"Speaker (\d+)", path)
    assert m, f"no speaker id found in {path}"
    return m.group(1)


def _collect_rows(group_dir):
    rows = []
    for dirpath, dirnames, filenames in os.walk(group_dir):
        if "text.txt" not in filenames:
            continue
        wav_dir = os.path.join(dirpath, "wav")
        if not os.path.isdir(wav_dir):
            continue
        speaker_id = _speaker_id_from_path(dirpath)
        with open(os.path.join(dirpath, "text.txt"), encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) != 2:
                    continue
                uid, syllables = parts
                wav_path = os.path.join(wav_dir, uid + ".wav")
                if not os.path.isfile(wav_path):
                    continue
                text = TSEK.join(syllables.split())
                rows.append({
                    "audio": wav_path,
                    "transcription": text,
                    "speaker_id": speaker_id,
                    "uid": uid,
                })
    return rows


def build_dialect(name, group_dir_name):
    from sklearn.model_selection import train_test_split
    from datasets import Dataset, DatasetDict

    group_dir = os.path.join(ROOT, group_dir_name)
    rows = _collect_rows(group_dir)
    speakers = sorted({r["speaker_id"] for r in rows})
    train_speakers, test_speakers = train_test_split(speakers, test_size=0.15, random_state=42)
    train_speakers, test_speakers = set(train_speakers), set(test_speakers)

    train_rows = [r for r in rows if r["speaker_id"] in train_speakers]
    test_rows = [r for r in rows if r["speaker_id"] in test_speakers]
    assert not (train_speakers & test_speakers)

    print(f"[{name}] {len(rows)} total rows, {len(speakers)} speakers -> "
          f"train={len(train_rows)} ({len(train_speakers)} spk), "
          f"test={len(test_rows)} ({len(test_speakers)} spk)")

    dd = DatasetDict({
        "train": Dataset.from_list(train_rows),
        "test": Dataset.from_list(test_rows),
    })
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "tibmd_muc", "processed", name)
    dd.save_to_disk(out_dir)
    print(f"  saved to {out_dir}")
    return dd


def main():
    for name, group_dir_name in GROUPS.items():
        build_dialect(name, group_dir_name)


if __name__ == "__main__":
    main()
