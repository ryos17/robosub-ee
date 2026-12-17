"""Training pairs for the thruster study (plan Task 4.1).

``noisy = s * h + n`` and ``target = s * h``: clean LibriSpeech speech ``s``
convolved with one of the four measured pool IRs ``h`` (``data/prepared/irs``,
lag 0 at index 160), plus thruster noise ``n`` from the train-side noise bank
(``data/prepared/noise``, both levels, all channels). The target keeps the pool
reverberation: the job is to remove the thrusters, not the room.

Direct path: as in `uwse.train.datasets.mix_pair`, the IR is trimmed to start
``guard = min(lag0, 64)`` samples before its lag-0 tap, so the acausal part of the
estimate (a fractional-delay sinc) survives while the speech is delayed by only
``guard`` samples. Target and noisy carry the same reverberant speech, so they are
sample-aligned by construction.

Per item (``default_rng([seed, i])``, so item ``i`` is deterministic): clean file,
crop (``segment_s``) or whole utterance (``segment_s=None``, for Whisper-LoRA), IR
and IR time-stretch U(1 +- ir_stretch), noise file (any channel and level: channel
swap) built from random crops joined with 10 ms crossfades, SNR U(snr_range) in the
300-8000 Hz band over speech-active samples (`uwse.uwsim.noise.mix_at_snr`), and a
common output gain to a level U(level_dbfs_range) dBFS RMS, scaled down further if
the noisy peak would exceed 0.99.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Sequence

import numpy as np
import torch
from scipy.signal import fftconvolve
from torch import Tensor
from torch.utils.data import Dataset

from uwse import audio
from uwse.train.datasets import time_stretch_ir
from uwse.uwsim.noise import mix_at_snr

__all__ = ["ThrusterPairs", "load_prepared_irs", "load_prepared_noises", "SNR_BAND"]

SNR_BAND = (300.0, 8000.0)
LAG0_INDEX = 160  # data/prepared/irs: lag 0 at 10 ms
GUARD_MAX = 64


def load_prepared_irs(prepared: str) -> tuple[list[np.ndarray], list[str]]:
    files = sorted(glob.glob(os.path.join(prepared, "irs", "ch*.wav")))
    if not files:
        raise FileNotFoundError(f"no IRs under {prepared}/irs")
    out = []
    for f in files:
        x, fs = audio.load(f)
        if fs != 16000:
            raise ValueError(f"{f}: expected 16 kHz, got {fs}")
        out.append(np.asarray(x, dtype=np.float64))
    return out, [os.path.splitext(os.path.basename(f))[0] for f in files]


def load_prepared_noises(prepared: str) -> tuple[list[np.ndarray], list[str]]:
    files = sorted(glob.glob(os.path.join(prepared, "noise", "L[12]_ch*.wav")))
    if not files:
        raise FileNotFoundError(f"no noise under {prepared}/noise")
    out = []
    for f in files:
        x, fs = audio.load(f)
        if fs != 16000:
            raise ValueError(f"{f}: expected 16 kHz, got {fs}")
        out.append(np.asarray(x, dtype=np.float64))
    return out, [os.path.splitext(os.path.basename(f))[0] for f in files]


def _key(key: Any) -> int:
    return int(key[0]) if isinstance(key, (tuple, list)) else int(key)


class ThrusterPairs(Dataset):
    """``(noisy[T], target[T], meta)`` float32 at 16 kHz; ``target = s * h`` (reverberant).

    ``clean_files``: audio paths (or arrays at ``fs``). ``durations`` (s, optional,
    same order) lets ``max_s`` drop long utterances without reading them.
    """

    def __init__(self, clean_files: Sequence[str | np.ndarray], irs: Sequence[np.ndarray],
                 noises: Sequence[np.ndarray], fs: int = 16000, *, n_items: int = 200_000,
                 seed: int = 0, segment_s: float | None = 4.0,
                 snr_range: tuple[float, float] = (-15.0, 5.0),
                 level_dbfs_range: tuple[float, float] = (-35.0, -15.0), ir_stretch: float = 0.02,
                 lag0_index: int = LAG0_INDEX, max_s: float | None = None,
                 durations: Sequence[float] | None = None,
                 ir_names: Sequence[str] | None = None, noise_names: Sequence[str] | None = None,
                 noise_piece_s: tuple[float, float] = (1.0, 4.0), xfade_s: float = 0.01) -> None:
        clean = list(clean_files)
        if max_s is not None:
            if durations is not None:
                keep = [k for k, d in enumerate(durations) if d <= max_s]
            else:
                keep = [k for k, c in enumerate(clean)
                        if not isinstance(c, (str, os.PathLike)) and np.size(c) <= max_s * fs]
                if any(isinstance(c, (str, os.PathLike)) for c in clean):
                    raise ValueError("max_s with file paths needs durations")
            clean = [clean[k] for k in keep]
        if not clean:
            raise ValueError("no clean speech")
        if not irs or not noises:
            raise ValueError("need at least one IR and one noise")
        self.clean = clean
        self.irs = [np.asarray(h, dtype=np.float64) for h in irs]
        self.noises = [np.asarray(n, dtype=np.float64) for n in noises]
        self.ir_names = list(ir_names) if ir_names else [f"ir{k}" for k in range(len(self.irs))]
        self.noise_names = (list(noise_names) if noise_names
                            else [f"noise{k}" for k in range(len(self.noises))])
        self.fs, self.n_items, self.seed, self.segment_s = int(fs), int(n_items), int(seed), segment_s
        self.snr_range, self.level_range = tuple(snr_range), tuple(level_dbfs_range)
        self.ir_stretch, self.lag0 = float(ir_stretch), int(lag0_index)
        self.max_s = max_s
        self.noise_piece_s, self.xfade_s = noise_piece_s, xfade_s

    @classmethod
    def from_prepared(cls, prepared: str, clean_files: Sequence[str | np.ndarray], **kw: Any
                      ) -> "ThrusterPairs":
        irs, irn = load_prepared_irs(prepared)
        noises, nn_ = load_prepared_noises(prepared)
        return cls(clean_files, irs, noises, 16000, ir_names=irn, noise_names=nn_, **kw)

    def __len__(self) -> int:
        return self.n_items

    # -- pieces -------------------------------------------------------------
    def _load(self, j: int) -> tuple[np.ndarray, str]:
        c = self.clean[j]
        if isinstance(c, (str, os.PathLike)):
            x, fs = audio.load(str(c))
            if x.ndim > 1:
                x = x[0]
            if fs != self.fs:
                x = audio.resample(x, fs, self.fs)
            return np.asarray(x, dtype=np.float64), str(c)
        return np.asarray(c, dtype=np.float64), f"array{j}"

    def _noise(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        """``n`` samples of one noise file: random crops joined with equal-power crossfades."""
        k = int(rng.integers(len(self.noises)))
        a = self.noises[k]
        nx = max(1, int(round(self.xfade_s * self.fs)))
        lo, hi = (int(s * self.fs) for s in self.noise_piece_s)
        out = np.zeros(0)
        fade = np.sin(0.5 * np.pi * (np.arange(nx) + 0.5) / nx)
        while out.size < n:
            L = min(int(rng.integers(lo, hi + 1)), a.size)
            off = int(rng.integers(0, a.size - L + 1))
            p = a[off:off + L]
            if out.size >= nx and p.size > nx:
                head = out[-nx:] * fade[::-1] + p[:nx] * fade
                out = np.concatenate([out[:-nx], head, p[nx:]])
            else:
                out = np.concatenate([out, p])
        return out[:n], k

    def components(self, key: Any) -> dict[str, Any]:
        """Every intermediate of item ``key`` (float64), for tests and debugging."""
        i = _key(key)
        rng = np.random.default_rng([self.seed, i])
        j = int(rng.integers(len(self.clean)))
        s, name = self._load(j)
        k = int(rng.integers(len(self.irs)))
        a = float(rng.uniform(1.0 - self.ir_stretch, 1.0 + self.ir_stretch)) if self.ir_stretch > 0 else 1.0
        h = time_stretch_ir(self.irs[k], a)
        p = int(round(self.lag0 * a))
        guard = min(p, GUARD_MAX)  # mirror mix_pair: keep the acausal half of the sinc
        h = h[p - guard:]
        pre, off = 0, 0
        if self.segment_s is not None:
            n = int(round(self.segment_s * self.fs))
            if s.size > n:
                off = int(rng.integers(0, s.size - n + 1))
                lo = max(0, off - h.size)  # reverberation of earlier speech enters the crop
                pre = off - lo
                s = s[lo:off + n]
            else:
                s = np.pad(s, (0, n - s.size))
        rev = fftconvolve(s, h)[: s.size][pre:]
        clean = s[pre:]
        noise, kn = self._noise(rev.size, rng)
        snr = float(rng.uniform(*self.snr_range))
        lvl = float(rng.uniform(*self.level_range))
        noisy, n_scaled = mix_at_snr(rev, noise, snr, self.fs, band=SNR_BAND)
        r = float(np.sqrt(np.mean(noisy ** 2)))
        g = 10.0 ** (lvl / 20.0) / r if r > 0 else 1.0
        peak = float(np.max(np.abs(noisy))) * g
        limited = peak > 0.99
        if limited:
            g *= 0.99 / peak
        utt = os.path.splitext(os.path.basename(name))[0]
        meta = {"path": name, "clean_file": name, "utt_id": utt, "snr_db": snr, "level_dbfs": lvl,
                "gain_db": float(20 * np.log10(g)), "peak_limited": bool(limited),
                "ir": self.ir_names[k], "stretch": a, "noise": self.noise_names[kn],
                "align_guard": guard, "crop_offset": off, "fs": self.fs, "index": i}
        return {"clean": clean, "rev": rev, "noise": n_scaled, "noisy": noisy, "gain": g, "meta": meta}

    def __getitem__(self, key: Any) -> tuple[Tensor, Tensor, dict]:
        c = self.components(key)
        g = c["gain"]
        noisy = torch.from_numpy((c["noisy"] * g).astype(np.float32))
        target = torch.from_numpy((c["rev"] * g).astype(np.float32))
        return noisy, target, c["meta"]
