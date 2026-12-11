"""Noise bank, synthetic bubble noise and speech-band SNR mixing.

Implements RESEARCH_PLAN.md section 5.2 (noise bank with split tags: T200 unit A
= train, unit B = test only; ambient; bubbles; flagged flow noise) and section 4.2
rows 15-18 (thruster, Minnaert bubbles, ambient, speech-band SNR).

Manifest format (``manifest.jsonl`` in the bank root, one JSON object per file)::

    {"path": "thruster/unitA_t50_1m.wav", "kind": "thruster", "split": "train",
     "unit": "A", "throttle": 50, "session": "S1", "flagged": false}

``kind`` is one of thruster | ambient | bubbles | flow | self | emi (free text is
allowed); ``split`` is train | test | diag. Flagged files (e.g. flow noise with the
jet on the array) are excluded unless ``include_flagged=True``. Without a manifest,
:func:`build_manifest` infers kind from the first sub-folder and puts paths
containing ``unitB``/``unit_b``/``test`` in the test split.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np
import soundfile as sf

from functools import lru_cache

from scipy.signal import butter, sosfilt, sosfilt_zi

from uwse.audio import resample

# The rest of the pool simulator (uwsim.chain, uwsim.physics, ...) was deleted with the
# pool plan; the two filter helpers this module needs were moved here verbatim.


@lru_cache(maxsize=64)
def _butter(order: int, wn: float | tuple[float, float], btype: str,
            fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Cached Butterworth design: (sos, sosfilt_zi(sos)). Shared arrays: never modify them
    (they cannot be flagged read-only because scipy's sosfilt wants writable buffers)."""
    sos = butter(order, list(wn) if isinstance(wn, tuple) else wn, btype=btype, fs=fs, output="sos")
    return sos, sosfilt_zi(sos)


# A run of exact zeros (bubble-noise gaps, zero padding) lets the states of an IIR
# cascade decay into subnormal floats, where x86 arithmetic is ~100x slower. A tone at
# fs/4 1e-150 x below the row peak keeps every state in the normal range; outputs differ
# from the plain filter only at the ~1e-150 relative level.
_DITHER_REL = 1e-150


def _dither(x: np.ndarray) -> np.ndarray:
    """``x`` plus the fs/4 dither tone (per-row scale); input without an exact zero is returned as is."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or x.all():
        return x
    pk = np.maximum(np.max(x, axis=-1, keepdims=True), -np.min(x, axis=-1, keepdims=True))
    y = x.copy()
    y[..., 1::4] += _DITHER_REL * pk
    y[..., 3::4] -= _DITHER_REL * pk
    return y


def sosfiltfilt_ftz(sos: np.ndarray, x: np.ndarray, zi: np.ndarray | None = None) -> np.ndarray:
    """``scipy.signal.sosfiltfilt(sos, x, axis=-1)`` without subnormal stalls (see ``_dither``).

    Same steps as scipy (odd extension by 3 * ntaps, steady-state initial conditions
    scaled by the first sample of each pass); ``zi`` = ``sosfilt_zi(sos)`` if precomputed.
    """
    x = _dither(x)
    ns = sos.shape[0]
    ntaps = 2 * ns + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    edge = 3 * ntaps
    if x.shape[-1] <= edge:
        raise ValueError(f"The length of the input vector x must be greater than padlen, which is {edge}.")
    ext = np.concatenate((2 * x[..., :1] - x[..., edge:0:-1], x,
                          2 * x[..., -1:] - x[..., -2:-(edge + 2):-1]), axis=-1)
    zi = (sosfilt_zi(sos) if zi is None else zi).reshape((ns,) + (1,) * (x.ndim - 1) + (2,))
    y, _ = sosfilt(sos, ext, axis=-1, zi=zi * ext[..., :1])
    y, _ = sosfilt(sos, y[..., ::-1], axis=-1, zi=zi * y[..., -1:])
    return y[..., ::-1][..., edge:-edge]


# --------------------------------------------------------------------------- noise bank


@dataclass
class NoiseItem:
    path: str
    kind: str
    split: str = "train"
    unit: str | None = None
    throttle: float | None = None
    session: str | None = None
    flagged: bool = False
    fs: int = 0
    frames: int = 0
    extra: dict = field(default_factory=dict)


# Folder kinds whose split/flag is fixed by section 5.2 regardless of file names.
_KIND_SPLIT = {"self": "test", "emi": "diag"}
_FLAGGED_KINDS = {"flow"}
_UNIT_B = re.compile(r"unit[\s_\-]*b(?![a-z])")
_UNIT_A = re.compile(r"unit[\s_\-]*a(?![a-z])")
_TEST = re.compile(r"(^|/)test(/|_|-|$)")


def _infer_item(root: str, rel: str) -> NoiseItem:
    """Tags from the path (fallback when no manifest exists; prefer an explicit manifest).

    Errs toward *test*: anything naming unit B or a ``test`` folder is held out, so a
    naming slip cannot leak held-out noise into training (section 5.4).
    """
    rel = rel.replace("\\", "/")
    parts = rel.split("/")
    kind = parts[0] if len(parts) > 1 else "ambient"
    low = rel.lower()
    unit = "B" if _UNIT_B.search(low) else ("A" if _UNIT_A.search(low) else None)
    split = "test" if (unit == "B" or _TEST.search(low)) else _KIND_SPLIT.get(kind.lower(), "train")
    flagged = "flag" in low or kind.lower() in _FLAGGED_KINDS
    return NoiseItem(path=rel, kind=kind, split=split, unit=unit, flagged=flagged)


def build_manifest(root: str, out: str | None = "manifest.jsonl") -> list[NoiseItem]:
    """Scan ``root`` for WAVs and infer tags from folder names; optionally write the manifest."""
    items = []
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            if fn.lower().endswith((".wav", ".flac")):
                rel = os.path.relpath(os.path.join(dirpath, fn), root)
                items.append(_infer_item(root, rel))
    items.sort(key=lambda it: it.path)
    if out:
        with open(os.path.join(root, out), "w", encoding="utf-8") as f:
            for it in items:
                d = asdict(it)
                d.pop("fs"), d.pop("frames")
                f.write(json.dumps(d) + "\n")
    return items


class NoiseBank:
    """Index over a folder of noise WAVs with split/kind tags and seeded segment draws.

    Files are never fully loaded: ``draw`` reads only the requested segment.
    """

    def __init__(self, root: str, fs: int = 48000, manifest: str | None = "manifest.jsonl",
                 include_flagged: bool = False) -> None:
        self.root = root
        self.fs = fs
        mpath = os.path.join(root, manifest) if manifest else None
        if mpath and os.path.isfile(mpath):
            items = []
            with open(mpath, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    known = {k: d.pop(k) for k in list(d) if k in NoiseItem.__dataclass_fields__}
                    items.append(NoiseItem(**known, extra=d))
        else:
            items = build_manifest(root, out=None)
        for it in items:
            info = sf.info(os.path.join(root, it.path))
            it.fs, it.frames = int(info.samplerate), int(info.frames)
        self.items = [it for it in items if (include_flagged or not it.flagged) and it.frames > 0]

    def __len__(self) -> int:
        return len(self.items)

    def select(self, kind: str | Iterable[str] | None = None,
               split: str | Iterable[str] | None = "train") -> list[NoiseItem]:
        kinds = {kind} if isinstance(kind, str) else (set(kind) if kind is not None else None)
        splits = {split} if isinstance(split, str) else (set(split) if split is not None else None)
        return [it for it in self.items
                if (kinds is None or it.kind in kinds) and (splits is None or it.split in splits)]

    def has(self, kind: str, split: str | None = "train") -> bool:
        return len(self.select(kind, split)) > 0

    def draw(self, n_samples: int, rng: np.random.Generator, kind: str | Iterable[str] | None = None,
             split: str | Iterable[str] | None = "train") -> tuple[np.ndarray, dict]:
        """Random segment of ``n_samples`` at ``self.fs`` (looped if the file is short).

        Returns (segment, info) where info names the file and offset for the metadata.
        """
        pool = self.select(kind, split)
        if not pool:
            raise ValueError(f"no noise files with kind={kind!r} split={split!r} in {self.root}")
        it = pool[int(rng.integers(len(pool)))]
        need = int(np.ceil(n_samples * it.fs / self.fs)) + 16
        if it.frames >= need:
            start = int(rng.integers(0, it.frames - need + 1))
            x, _ = sf.read(os.path.join(self.root, it.path), start=start, stop=start + need,
                           dtype="float64", always_2d=True)
        else:
            start = 0
            x, _ = sf.read(os.path.join(self.root, it.path), dtype="float64", always_2d=True)
            x = np.tile(x, (int(np.ceil(need / x.shape[0])), 1))[:need]
        x = x[:, 0]  # first channel; multichannel noise is out of scope for v0
        if it.fs != self.fs:
            x = resample(x, it.fs, self.fs)
        x = x[:n_samples]
        if x.size < n_samples:
            x = np.pad(x, (0, n_samples - x.size))
        return x, {"path": it.path, "kind": it.kind, "split": it.split, "unit": it.unit,
                   "start": start, "fs_file": it.fs}


def synthetic_noise(n_samples: int, fs: int, rng: np.random.Generator,
                    slope_db_per_oct: float = -3.0) -> np.ndarray:
    """Gaussian noise with a power slope in dB/octave (fallback when no bank is given).

    For smoke tests only: it is not a model of any recorded underwater noise.
    """
    w = rng.standard_normal(n_samples)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n_samples, 1.0 / fs)
    f[0] = f[1] if f.size > 1 else 1.0
    W *= (f / 1000.0) ** (slope_db_per_oct / (20 * np.log10(2)))
    y = np.fft.irfft(W, n_samples)
    return y / (np.std(y) + 1e-20)


def tonal_noise(n_samples: int, fs: int, rng: np.random.Generator, f0: float = 120.0,
                f_max: float = 4000.0, slope_db_per_oct: float = -3.0, wobble: float = 0.002,
                floor_rel_db: float = -15.0) -> np.ndarray:
    """Harmonic hum (pump or motor tonals) over a white floor, unit RMS.

    Harmonics k*f0 up to ``f_max`` with power falling ``slope_db_per_oct`` per
    octave of k, random phases and a slow common frequency wobble (relative
    deviation ``wobble``, 0.1-0.5 Hz). Not drawn in training: it is a held-out
    noise family for the stress suite, not a model of a measured pump.
    """
    t = np.arange(n_samples) / fs
    fm = float(rng.uniform(0.1, 0.5))
    dev = 1.0 + wobble * np.sin(2 * np.pi * fm * t + rng.uniform(0, 2 * np.pi))
    phase = 2 * np.pi * np.cumsum(dev) * f0 / fs  # instantaneous phase of the fundamental
    y = np.zeros(n_samples)
    for k in range(1, int(f_max // f0) + 1):
        amp = 10.0 ** (slope_db_per_oct * np.log2(k) / 20.0)
        y += amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    y /= np.std(y) + 1e-20
    if floor_rel_db is not None:
        y += 10.0 ** (floor_rel_db / 20.0) * rng.standard_normal(n_samples)
    return y / (np.std(y) + 1e-20)


def speech_shaped_noise(speech: np.ndarray, rng: np.random.Generator, smooth_oct: float = 1 / 3) -> np.ndarray:
    """Gaussian noise with the long-term spectrum of ``speech``, unit RMS.

    The power spectrum of ``speech`` is smoothed over ``smooth_oct`` octaves and
    given random phases, so the per-band SNR against that same speech is flat.
    Used by the exploratory sex-gap test, never sampled in training.
    """
    x = np.asarray(speech, dtype=np.float64)
    n = x.size
    Pxx = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(n, 1.0)
    c = np.concatenate([[0.0], np.cumsum(Pxx)])
    k = np.arange(f.size)
    half = 2.0 ** (smooth_oct / 2)
    lo = np.clip(np.floor(k / half).astype(int), 0, f.size - 1)
    hi = np.clip(np.ceil(k * half).astype(int), lo + 1, f.size)
    S = (c[hi] - c[lo]) / (hi - lo)  # mean power over [k / half, k * half)
    W = np.fft.rfft(rng.standard_normal(n)) * np.sqrt(S)
    y = np.fft.irfft(W, n)
    return y / (np.std(y) + 1e-20)


# --------------------------------------------------------------------------- bubbles


def minnaert_frequency(a: np.ndarray | float, depth_m: float = 0.0) -> np.ndarray:
    """Minnaert resonance f0 = (1/2 pi a) sqrt(3 gamma p / rho) (about 3.29/a Hz near the surface)."""
    gamma, rho, p = 1.4, 998.0, 101325.0 + 998.0 * 9.81 * depth_m
    return np.sqrt(3 * gamma * p / rho) / (2 * np.pi * np.asarray(a, dtype=np.float64))


def bubble_noise(fs: int, dur: float, rate: float, radius_range: tuple[float, float] = (0.5e-3, 3e-3),
                 rng: np.random.Generator | None = None, damping: float = 0.03) -> np.ndarray:
    """Poisson train of Minnaert bursts (section 4.2 row 16).

    Each bubble is a damped sinusoid sin(2 pi f0 t) exp(-pi delta f0 t) with
    radius drawn log-uniformly from ``radius_range`` (m), amplitude log-normal
    (sigma 6 dB) and total dimensionless damping ``delta`` (0.03: an
    uncalibrated mid-range value for mm bubbles). Returns unit-RMS noise
    (zeros if rate == 0).
    """
    rng = rng if rng is not None else np.random.default_rng()
    n = int(round(fs * dur))
    y = np.zeros(n)
    if rate <= 0 or n == 0:
        return y
    n_b = rng.poisson(rate * dur)
    if n_b == 0:
        return y
    starts = rng.integers(0, n, size=n_b)
    radii = np.exp(rng.uniform(np.log(radius_range[0]), np.log(radius_range[1]), size=n_b))
    f0 = minnaert_frequency(radii)
    amps = 10.0 ** (rng.normal(0.0, 6.0, size=n_b) / 20.0)
    for s0, f, a in zip(starts, f0, amps):
        alpha = np.pi * damping * f
        L = min(n - s0, int(np.ceil(7.0 / alpha * fs)))  # ~60 dB decay
        t = np.arange(L) / fs
        y[s0: s0 + L] += a * np.sin(2 * np.pi * f * t) * np.exp(-alpha * t)
    r = np.sqrt(np.mean(y ** 2))
    return y / r if r > 0 else y


# --------------------------------------------------------------------------- SNR mixing


def energy_vad(x: np.ndarray, fs: int, frame_s: float = 0.02, threshold_db: float = -40.0) -> np.ndarray:
    """Sample mask of frames whose energy is within ``threshold_db`` of the loudest frame."""
    x = np.asarray(x, dtype=np.float64)
    hop = max(1, int(round(frame_s * fs)))
    n_fr = int(np.ceil(x.size / hop))
    xp = np.pad(x, (0, n_fr * hop - x.size))
    e = np.mean(xp.reshape(n_fr, hop) ** 2, axis=1)
    if not np.any(e > 0):
        return np.zeros(x.size, dtype=bool)
    act = 10 * np.log10(e + 1e-30) >= 10 * np.log10(e.max()) + threshold_db
    return np.repeat(act, hop)[: x.size]


def _band(x: np.ndarray, fs: int, band: tuple[float, float] | None) -> np.ndarray:
    if band is None:
        return x
    lo, hi = band
    hi_ok = hi is not None and hi < 0.49 * fs
    if lo and hi_ok:
        sos, zi = _butter(4, (float(lo), float(hi)), "band", float(fs))
    elif lo:
        sos, zi = _butter(4, float(lo), "high", float(fs))
    elif hi_ok:
        sos, zi = _butter(4, float(hi), "low", float(fs))
    else:
        return x
    return sosfiltfilt_ftz(sos, x, zi)


def band_snr_db(speech: np.ndarray, noise: np.ndarray, fs: int,
                band: tuple[float, float] | None = (500.0, 8000.0),
                active_mask: np.ndarray | None = None) -> float:
    """Speech-band SNR over speech-active samples (section 4.2 row 18)."""
    if active_mask is None:
        active_mask = energy_vad(speech, fs)
    m = np.asarray(active_mask, dtype=bool)
    if not m.any():
        m = np.ones_like(m)
    sb, nb = _band(np.stack([speech, noise]), fs, band)  # one row-wise filter call for both
    ps = np.mean(sb[m] ** 2)
    pn = np.mean(nb[m] ** 2)
    return float(10 * np.log10((ps + 1e-30) / (pn + 1e-30)))


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Tile or crop ``x`` to length ``n``."""
    if x.size >= n:
        return x[:n]
    return np.tile(x, int(np.ceil(n / max(x.size, 1))))[:n]


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float, fs: int,
               band: tuple[float, float] | None = (500.0, 8000.0),
               active_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Scale ``noise`` so the speech-band, speech-active SNR equals ``snr_db``.

    SNR = 10 log10( mean(s_b^2 | active) / mean(n_b^2 | active) ), where _b is the
    zero-phase band-pass ``band`` and ``active`` comes from ``active_mask`` or an
    energy VAD on ``speech``. Returns (speech + scaled_noise, scaled_noise).
    """
    speech = np.asarray(speech, dtype=np.float64)
    noise = fit_length(np.asarray(noise, dtype=np.float64), speech.size)
    cur = band_snr_db(speech, noise, fs, band, active_mask)
    if not np.isfinite(cur) or np.all(noise == 0):
        return speech.copy(), noise
    g = 10.0 ** ((cur - snr_db) / 20.0)
    n = noise * g
    return speech + n, n


def combine_noises(components: Sequence[tuple[np.ndarray, float]]) -> np.ndarray:
    """Sum unit-RMS-normalized components with relative levels in dB."""
    out = None
    for x, rel_db in components:
        r = np.sqrt(np.mean(x ** 2))
        if r <= 0:
            continue
        y = x / r * 10.0 ** (rel_db / 20.0)
        out = y if out is None else out + y
    return out
