"""Model-agnostic fine-tuning (RESEARCH_PLAN.md §7.2-7.4; conditions C2, C3, C7-C10).

loop          `train(adapter, train_ds, val_ds, cfg)` / generic `fit`; AdamW, warm-up +
              cosine, clipping, audio-seconds batching, early stopping, resume,
              JSONL log with measured throughput (W4 smoke test)
datasets      measured-IR replay (C9), synthetic, cropping/resampling wrappers,
              frozen val-set builder
whisper_lora  C8: Whisper large-v3 + LoRA (transformers + peft, imported lazily)

CLI: ``python scripts/train.py --config configs/c8_whisper_lora.yaml``.
"""

from .datasets import (
    ReplayPairs,
    Resampled,
    SegmentDataset,
    SyntheticPairs,
    WavPairs,
    build_val_set,
    collate_pairs,
    list_audio_files,
)
from .loop import (
    AdapterTrainable,
    StepBatchSampler,
    TrainConfig,
    TrainResult,
    evaluate,
    fit,
    lr_at,
    lr_factor,
    seed_everything,
    train,
)

__all__ = [
    "AdapterTrainable", "StepBatchSampler", "TrainConfig", "TrainResult", "evaluate", "fit",
    "lr_at", "lr_factor", "seed_everything", "train",
    "ReplayPairs", "Resampled", "SegmentDataset", "SyntheticPairs", "WavPairs", "build_val_set",
    "collate_pairs", "list_audio_files",
]
