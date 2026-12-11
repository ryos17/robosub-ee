"""Checkpoint-selection metrics on the real dev set (plan Task 4.3).

Both are called by `uwse.train.loop.fit` through its ``val_fn`` hook (model in eval
mode, ``torch.no_grad``, the run's autocast) and return ``(value, extras)`` with
lower-is-better ``value``:

- `SEDevSISDR`       S2: minus the mean SI-SDR (dB) of the enhanced dev cuts against
                     the lag-shifted clean-take cut, over the sentence interval.
- `WhisperDevWER`    S3: corpus WER (%) of greedy decodes of the dev cuts by the
                     LoRA model (Whisper text normalizer).

The items come from `uwse.thruster.devset.load_dev_items` (train side only).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from tqdm import tqdm

from uwse.evaluation.metrics import si_sdr

__all__ = ["SEDevSISDR", "WhisperDevWER"]


def _by_level(items: Sequence[dict], vals: Sequence[float], prefix: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for lvl in sorted({it["level"] for it in items}):
        v = [x for it, x in zip(items, vals) if it["level"] == lvl]
        out[f"{prefix}_{lvl}"] = float(np.mean(v))
    return out


class SEDevSISDR:
    """``val_fn(adapter)`` -> (-mean dev SI-SDR, extras). Uses ``adapter.forward_train``."""

    def __init__(self, items: Sequence[dict[str, Any]]) -> None:
        if not items:
            raise ValueError("empty dev set")
        self.items = list(items)
        self.input_sisdr = [self._score(it["noisy"], it) for it in self.items]

    @staticmethod
    def _score(y: np.ndarray, it: dict[str, Any]) -> float:
        a, b = it["interval"]
        return si_sdr(np.asarray(y[a:b], dtype=np.float64), it["ref"][a:b])

    def __call__(self, adapter) -> tuple[float, dict[str, float]]:
        vals = []
        for it in tqdm(self.items, desc="dev SI-SDR", leave=False):
            x = torch.from_numpy(it["noisy"].astype(np.float32))[None].to(adapter.device)
            y = adapter.forward_train(x)[0].float().cpu().numpy()
            vals.append(self._score(y, it))
        m = float(np.mean(vals))
        extras = {"dev_sisdr": m, "dev_input_sisdr": float(np.mean(self.input_sisdr)),
                  **_by_level(self.items, vals, "dev_sisdr")}
        return -m, extras


class WhisperDevWER:
    """``val_fn(model, processor)`` -> (dev corpus WER in %, extras); greedy decoding."""

    def __init__(self, items: Sequence[dict[str, Any]], batch_size: int = 8,
                 max_new_tokens: int = 220, language: str = "en") -> None:
        if not items:
            raise ValueError("empty dev set")
        self.items, self.bs = list(items), int(batch_size)
        self.max_new_tokens, self.language = max_new_tokens, language

    def decode(self, model, processor) -> list[str]:
        dev = next(p for p in model.parameters()).device
        dtype = next((p.dtype for p in model.parameters() if not p.requires_grad), torch.float32)
        hyps: list[str] = []
        for k in tqdm(range(0, len(self.items), self.bs), desc="dev WER", leave=False):
            chunk = self.items[k:k + self.bs]
            audios = [np.asarray(it["noisy"], dtype=np.float32) for it in chunk]
            feats = processor.feature_extractor(audios, sampling_rate=16000,
                                                return_tensors="pt").input_features
            out = model.generate(input_features=feats.to(dev, dtype=dtype), language=self.language,
                                 task="transcribe", num_beams=1, do_sample=False,
                                 max_new_tokens=self.max_new_tokens, use_cache=True)
            hyps += processor.batch_decode(out, skip_special_tokens=True)
        return hyps

    def __call__(self, model, processor) -> tuple[float, dict[str, float]]:
        from uwse.evaluation.asr import corpus_wer

        hyps = self.decode(model, processor)
        refs = [it["text"] for it in self.items]
        c = corpus_wer(refs, hyps)
        wer = 100.0 * (c.substitutions + c.deletions + c.insertions) / max(1, c.n_ref)
        extras = {"dev_wer": wer}
        for lvl in sorted({it["level"] for it in self.items}):
            sel = [i for i, it in enumerate(self.items) if it["level"] == lvl]
            cl = corpus_wer([refs[i] for i in sel], [hyps[i] for i in sel])
            extras[f"dev_wer_{lvl}"] = 100.0 * (cl.substitutions + cl.deletions + cl.insertions) / max(1, cl.n_ref)
        extras["dev_example"] = hyps[0][:120]
        return wer, extras
