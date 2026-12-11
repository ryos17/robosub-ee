"""Model-agnostic fine-tuning used by the thruster study (S2 enhancer, S3 Whisper LoRA).

loop          `train(adapter, train_ds, val_ds, cfg)` / generic `fit`; AdamW, warm-up +
              cosine, clipping, audio-seconds batching, early stopping, resume,
              JSONL log with measured throughput
datasets      measured-IR replay, synthetic, cropping/resampling wrappers,
              frozen val-set builder
whisper_lora  Whisper large-v3 + LoRA (transformers + peft, imported lazily)

CLI: ``python scripts/train.py --config configs/s3_whisper_lora_thruster.yaml``.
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
