"""Force every model save (final saves and the Trainer's periodic mid-training checkpoints)
to use small shards, capped at 500MB per file rather than the HF default of 5GB.

Smaller shards mean each file write is smaller and completes faster, so an interruption or a
full disk mid-write corrupts less (a partial shard rather than a partial 5GB+ file), and a
retried save has less to redo. Applied via monkeypatching the model
instance's save_pretrained, which covers both our own explicit `model.save_pretrained(...)`
calls and the HF Trainer's internal checkpoint saves (Trainer._save calls
`self.model.save_pretrained(...)` directly, with no TrainingArguments-level hook to configure
shard size).
"""
MAX_SHARD_SIZE = "500MB"


def cap_shard_size(model, max_shard_size=MAX_SHARD_SIZE):
    """Patch model.save_pretrained so every call defaults to a small max_shard_size."""
    original_save_pretrained = model.save_pretrained

    def _save_pretrained_capped(*args, **kwargs):
        kwargs.setdefault("max_shard_size", max_shard_size)
        return original_save_pretrained(*args, **kwargs)

    model.save_pretrained = _save_pretrained_capped
    return model
