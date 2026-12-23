"""Build a speaker-disjoint HF DatasetDict from the XBMU-AMDO31 corpus.

Layout on disk (after extraction):
  data/xbmu_amdo31/xbmu_amdo31/data/wav/{train,dev,test}/<spk-folder>/<spk-folder>-<uid>.wav
  data/xbmu_amdo31/xbmu_amdo31/data/transcript/transcript_clean.txt   ("<uid> <syllables space-separated>")
  data/xbmu_amdo31/xbmu_amdo31/data/transcript/{dev,test}_text        ("<uid> <syllables space-separated>")
  data/xbmu_amdo31/xbmu_amdo31/data/transcript/xbmu_amdo31_train_uid  (uid list, one per line)

Notes:
- transcript_clean.txt syllables are space-delimited, not tsek-delimited (the corpus's own
  convention differs from NICT-Tib1's native orthography). We rejoin with the tsek mark (་)
  so CER/SER/SWER computation is consistent with the other corpora.
- The official train/dev/test uid sets are already speaker-disjoint (verified: prefix before
  "_" in each uid is the speaker id; zero overlap across the three sets, asserted below), so the
  official split is used as is.
"""
import os
import glob

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "xbmu_amdo31", "xbmu_amdo31")
WAV_DIR = os.path.join(ROOT, "data", "wav")
TRANSCRIPT_DIR = os.path.join(ROOT, "data", "transcript")
TSEK = "་"


def _load_clean_transcripts():
    uid2text = {}
    with open(os.path.join(TRANSCRIPT_DIR, "transcript_clean.txt"), encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            uid, syllables = parts
            uid2text[uid] = TSEK.join(syllables.split())
    return uid2text


def _load_uid_list(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip().split()[0] for line in f if line.strip()]


def _index_wavs(split):
    # <split>/<spk-folder>/<spk-folder>-<uid>.wav ; uid may itself contain underscores
    pattern = os.path.join(WAV_DIR, split, "*", "*.wav")
    uid2path = {}
    for path in glob.glob(pattern):
        fname = os.path.basename(path)[:-4]  # strip .wav
        spk_folder = os.path.basename(os.path.dirname(path))
        prefix = spk_folder + "-"
        assert fname.startswith(prefix), f"unexpected filename {fname} in {spk_folder}"
        uid = fname[len(prefix):]
        uid2path[uid] = path
    return uid2path


def build_split(split_name, uids, uid2text, uid2path):
    rows = []
    missing_text, missing_audio = 0, 0
    for uid in uids:
        text = uid2text.get(uid)
        path = uid2path.get(uid)
        if text is None:
            missing_text += 1
            continue
        if path is None:
            missing_audio += 1
            continue
        speaker_id = uid.split("_")[0]
        rows.append({"audio": path, "transcription": text, "speaker_id": speaker_id, "uid": uid})
    print(f"[{split_name}] {len(rows)} usable rows, {missing_text} missing text, {missing_audio} missing audio")
    return rows


def main():
    from datasets import Dataset, DatasetDict, Audio

    uid2text = _load_clean_transcripts()
    train_uids = _load_uid_list(os.path.join(TRANSCRIPT_DIR, "xbmu_amdo31_train_uid"))
    dev_uids = _load_uid_list(os.path.join(TRANSCRIPT_DIR, "dev_text"))
    test_uids = _load_uid_list(os.path.join(TRANSCRIPT_DIR, "test_text"))

    uid2path_train = _index_wavs("train")
    uid2path_dev = _index_wavs("dev")
    uid2path_test = _index_wavs("test")

    train_rows = build_split("train", train_uids, uid2text, uid2path_train)
    dev_rows = build_split("dev", dev_uids, uid2text, uid2path_dev)
    test_rows = build_split("test", test_uids, uid2text, uid2path_test)

    # speaker-disjointness sanity check
    train_spk = {r["speaker_id"] for r in train_rows}
    dev_spk = {r["speaker_id"] for r in dev_rows}
    test_spk = {r["speaker_id"] for r in test_rows}
    assert not (train_spk & dev_spk), "train/dev speaker leakage"
    assert not (train_spk & test_spk), "train/test speaker leakage"
    assert not (dev_spk & test_spk), "dev/test speaker leakage"
    print(f"speakers: train={len(train_spk)} dev={len(dev_spk)} test={len(test_spk)}")

    # NOTE: deliberately NOT casting the "audio" column to the Audio() feature type here.
    # Doing so before save_to_disk embeds the audio bytes into the saved arrow files,
    # duplicating the raw WAVs already on disk (it roughly doubles this corpus's footprint).
    # Keep "audio" as a plain path string; the training/eval scripts cast it to
    # Audio(sampling_rate=16000) lazily.
    dd = DatasetDict({
        "train": Dataset.from_list(train_rows),
        "dev": Dataset.from_list(dev_rows),
        "test": Dataset.from_list(test_rows),
    })

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "xbmu_amdo31", "processed")
    dd.save_to_disk(out_dir)
    print(f"saved to {out_dir}")
    print(dd)


if __name__ == "__main__":
    main()
