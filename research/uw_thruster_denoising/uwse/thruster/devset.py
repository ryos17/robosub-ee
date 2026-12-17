"""The real dev set for checkpoint selection (plan Task 4.3; design "Real dev set").

Train-side sentences (idx 0-34) of the L1 and L2 takes, each against the clean-take
cut of the same channel and sentence, shifted by the row's ``lag_samples``
(``ref[n] = clean[n - lag]``, see data/README.md). Rows whose lag estimate is weak
(``lag_psr_db < 3`` dB) use the median lag of the reliable train-side rows of the same
take and channel. Rows with ``played: false`` are dropped (in either take). Scores
are computed on the sentence interval of the cut, ``[pad_s, len - pad_s]``: a cut
covers the sentence plus 0.25 s on each side.

Test-side rows are never returned: this set is used to pick checkpoints.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from uwse import audio

__all__ = ["load_dev_items", "shift_reference", "MIN_LAG_PSR_DB"]

MIN_LAG_PSR_DB = 3.0


def shift_reference(clean: np.ndarray, lag: int, n: int) -> np.ndarray:
    """``out[k] = clean[k - lag]`` for k < n, zero where undefined."""
    out = np.zeros(n, dtype=np.float64)
    lo, hi = max(0, lag), min(n, clean.size + lag)
    if hi > lo:
        out[lo:hi] = clean[lo - lag:hi - lag]
    return out


def _rows(prepared: str) -> list[dict[str, Any]]:
    with open(os.path.join(prepared, "cuts", "index.jsonl"), encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_dev_items(prepared: str, levels: Sequence[str] = ("L1", "L2"), channels: str | Sequence[int] = "all",
                   max_items: int | None = None, pad_s: float = 0.25, fs: int = 16000) -> list[dict[str, Any]]:
    """List of dicts: ``noisy``, ``ref`` (lag-shifted clean, same length), ``interval``
    (sample range of the sentence), ``text``, ``level``, ``take``, ``ch``, ``idx``, ``lag``.

    ``channels``: "all", "rotate" (one channel per sentence and level, cycling through
    the four: ch = (idx + 2 * level_number) % 4, so every channel is used) or a list.
    """
    rows = [r for r in _rows(prepared) if r["side"] == "train"]
    clean = {(r["ch"], r["idx"]): r for r in rows if r["level"] == "clean" and r["played"]}
    good: dict[tuple[str, int], list[int]] = defaultdict(list)
    for r in rows:
        if r["level"] != "clean" and r["played"] and (r["lag_psr_db"] is None or r["lag_psr_db"] >= MIN_LAG_PSR_DB):
            good[(r["take"], r["ch"])].append(int(r["lag_samples"]))
    items = []
    for r in sorted(rows, key=lambda r: (list(levels).index(r["level"]) if r["level"] in levels else 99,
                                         r["idx"], r["ch"])):
        if r["level"] not in levels or not r["played"] or (r["ch"], r["idx"]) not in clean:
            continue
        lvl_no = list(levels).index(r["level"])
        if channels == "rotate":
            if r["ch"] != (r["idx"] + 2 * lvl_no) % 4:
                continue
        elif channels != "all" and r["ch"] not in channels:
            continue
        lag = int(r["lag_samples"])
        if r["lag_psr_db"] is not None and r["lag_psr_db"] < MIN_LAG_PSR_DB and good[(r["take"], r["ch"])]:
            lag = int(round(float(np.median(good[(r["take"], r["ch"])]))))
        x, fx = audio.load(os.path.join(prepared, r["path"]))
        c, fc = audio.load(os.path.join(prepared, clean[(r["ch"], r["idx"])]["path"]))
        if fx != fs or fc != fs:
            raise ValueError(f"expected {fs} Hz cuts")
        x = np.asarray(x, dtype=np.float64)
        ref = shift_reference(np.asarray(c, dtype=np.float64), lag, x.size)
        p = int(round(pad_s * fs))
        items.append({"noisy": x, "ref": ref, "interval": (p, max(p + 1, x.size - p)),
                      "text": r["text"], "level": r["level"], "take": r["take"], "ch": int(r["ch"]),
                      "idx": int(r["idx"]), "lag": lag, "item_id": r.get("item_id")})
        if max_items is not None and len(items) >= max_items:
            break
    return items
