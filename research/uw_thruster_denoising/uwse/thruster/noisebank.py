"""Thruster-noise bank from the speech-free parts of a take (plan Task 2.4).

Noise comes from source-time regions that hold neither a sentence nor a chirp:
the ~1 s gaps between sentences and the chirp-to-chirp gaps between blocks
(chirps cut out), each trimmed by ``trim_s`` so the pool's reverberant tail of
speech or chirp stays out. Only blocks of one side are used (train side for the
training noise bank), so no test-side audio leaks into training.

Intervals are mapped to take time per channel with that channel's own block
alignment (``source_to_take``): ch0/ch1 and ch2/ch3 sit on boards with
independent clocks, so alignments are never shared across channels.

A take's pre-roll (before the first chirp) is noise too when the thrusters were
already running; :func:`extract_preroll` keeps it only when its 300-8000 Hz
level is within ``tol_db`` of that take's gap noise.

Torch-free (numpy/scipy only).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from uwse.audio import resample
from uwse.evaluation.align import fractional_resample
from uwse.thruster.align import BlockAlign, source_to_take
from uwse.thruster.layout import TEST_BLOCKS, TRAIN_BLOCKS, SourceLayout

__all__ = [
    "gap_intervals",
    "extract_noise",
    "preroll_interval",
    "extract_preroll",
    "band_level_db",
]

_SIDES = {"train": TRAIN_BLOCKS, "test": TEST_BLOCKS}


def _speech_bounds(source: np.ndarray, fs: int, t0: float, t1: float, thr_db: float,
                   frame_s: float) -> tuple[float, float]:
    """First/last source frame inside [t0, t1] whose power exceeds ``thr_db``."""
    h = int(round(frame_s * fs))
    a = int(np.floor(t0 * fs / h)) * h  # frames on the global grid
    b = int(np.ceil(t1 * fs))
    seg = source[a:b]
    n = len(seg) // h
    if n == 0:
        return t0, t1
    e = 10 * np.log10(np.mean(seg[: n * h].reshape(n, h) ** 2, axis=1) + 1e-20)
    act = np.flatnonzero(e > thr_db)
    if len(act) == 0:
        return t0, t1
    return max(t0, (a + act[0] * h) / fs), min(t1, (a + (act[-1] + 1) * h) / fs)


def gap_intervals(
    layout: SourceLayout,
    side: str = "train",
    trim_s: float = 0.2,
    chirp_s: float = 0.25,
    min_len_s: float = 0.1,
    source: np.ndarray | None = None,
    speech_rel_db: float = -40.0,
    frame_s: float = 0.01,
) -> list[tuple[float, float]]:
    """Source-time intervals with no sentence and no chirp on ``side``, trimmed.

    Covers the side's blocks from the end of its first block's first chirp to
    its last block's last chirp, including the gaps between consecutive blocks
    of the side (chirps cut out). Each interval is shrunk by ``trim_s`` at both
    ends; intervals shorter than ``min_len_s`` are dropped. Sorted.

    ``source`` (the 48 kHz source, ``layout.fs``): if given, each sentence's
    bounds shrink to its first/last ``frame_s`` frame within ``speech_rel_db``
    of the source's loudest frame, so the silence an utterance carries at its
    head and tail joins the neighbouring gaps (about +15 s on the train side).
    """
    if side not in _SIDES:
        raise ValueError(f"side must be 'train' or 'test', got {side!r}")
    blocks = [b for b in _SIDES[side] if 2 * b + 1 < len(layout.chirps_s)]
    thr = None
    if source is not None:
        source = np.asarray(source, float)
        if source.ndim != 1:
            raise ValueError("source must be mono")
        h = int(round(frame_s * layout.fs))
        n = len(source) // h
        peak = np.max(np.mean(source[: n * h].reshape(n, h) ** 2, axis=1))
        thr = 10 * np.log10(peak + 1e-20) + speech_rel_db

    raw: list[tuple[float, float]] = []
    for i, b in enumerate(blocks):
        c1, c2 = layout.block_chirps(b)
        edge = c1 + chirp_s
        for s in sorted((s for s in layout.sentences if s.block == b), key=lambda s: s.start_s):
            s0, s1 = s.start_s, s.end_s
            if thr is not None:
                s0, s1 = _speech_bounds(source, layout.fs, s0, s1, thr, frame_s)
            raw.append((edge, s0))
            edge = s1
        raw.append((edge, c2))
        if i + 1 < len(blocks) and blocks[i + 1] == b + 1:
            raw.append((c2 + chirp_s, layout.block_chirps(b + 1)[0]))
    out = []
    for t0, t1 in raw:
        t0, t1 = t0 + trim_s, t1 - trim_s
        if t1 - t0 >= min_len_s:
            out.append((float(t0), float(t1)))
    return sorted(out)


def _channel(take: np.ndarray, ch: int | None) -> np.ndarray:
    take = np.asarray(take, float)
    if take.ndim == 1:
        return take
    if take.ndim == 2 and ch is not None:
        return take[ch]  # (C, T), as uwse.audio.load returns
    raise ValueError("take must be (T,) or (C, T) with ch given")


def _nearest_block(aligns_by_block: dict[int, BlockAlign], layout: SourceLayout,
                   t0: float, t1: float, chirp_s: float) -> int:
    def dist(b: int) -> float:
        c1, c2 = layout.block_chirps(b)
        lo, hi = c1, c2 + chirp_s
        return max(lo - t0, 0.0) + max(t1 - hi, 0.0)

    return min(aligns_by_block, key=lambda b: (dist(b), b))


def _cut(x: np.ndarray, fs_take: int, T0: float, ratio: float, n_take: int,
         fs_out: int, n_out: int) -> np.ndarray:
    """``n_out`` samples at ``fs_out`` (source clock) starting at take time ``T0``."""
    pos = T0 * fs_take + np.arange(n_take) * ratio
    seg = fractional_resample(x, pos)  # drift-corrected, still at fs_take
    y = resample(seg, fs_take, fs_out)
    if len(y) < n_out:
        y = np.pad(y, (0, n_out - len(y)))
    return y[:n_out]


def _xfade_concat(segs: list[np.ndarray], nx: int) -> np.ndarray:
    """Concatenate with an ``nx``-sample equal-power crossfade (uncorrelated noise)."""
    if not segs:
        return np.zeros(0)
    if nx <= 0:
        return np.concatenate(segs)
    w = np.sin(0.5 * np.pi * (np.arange(nx) + 0.5) / nx)
    out = segs[0].copy()
    for s in segs[1:]:
        out[-nx:] = out[-nx:] * w[::-1] + s[:nx] * w
        out = np.concatenate([out, s[nx:]])
    return out


def extract_noise(
    take: np.ndarray,
    fs_take: int,
    aligns: list[BlockAlign],
    layout: SourceLayout,
    ch: int,
    fs_out: int = 16000,
    side: str = "train",
    xfade_s: float = 0.01,
    intervals: list[tuple[float, float]] | None = None,
    chirp_s: float = 0.25,
) -> np.ndarray:
    """Concatenated noise-only audio of channel ``ch`` at ``fs_out``.

    ``take``: (T,) audio of channel ``ch`` or (C, T) multichannel. ``aligns``:
    BlockAligns of this take; only those with ``.ch == ch`` are used (ValueError
    if there are none). ``intervals`` defaults to ``gap_intervals(layout, side)``.
    Each interval of source length L becomes ``round(L*fs_out)`` samples on the
    source clock (drift-corrected); an interval between blocks uses the nearest
    aligned block. Intervals that fall outside the take are skipped. Segments
    join with an equal-power crossfade of ``round(xfade_s*fs_out)`` samples, so
    the output is ``sum(n_i) - n_x*(k-1)`` long.
    """
    x = _channel(take, ch)
    mine = {a.block: a for a in aligns if a.ch == ch}
    if not mine:
        raise ValueError(f"no BlockAlign for channel {ch}")
    own = list(mine.values())
    if intervals is None:
        intervals = gap_intervals(layout, side, chirp_s=chirp_s)
    nx = int(round(xfade_s * fs_out))
    segs = []
    for t0, t1 in intervals:
        b = _nearest_block(mine, layout, t0, t1, chirp_s)
        T0 = source_to_take(own, layout, t0, b)
        T1 = source_to_take(own, layout, t1, b)
        if T0 < 0 or T1 * fs_take > len(x):
            continue
        n_out = int(round((t1 - t0) * fs_out))
        if n_out <= 2 * nx:
            continue
        ratio = 1.0 + mine[b].drift_ppm * 1e-6
        n_take = int(round((t1 - t0) * fs_take))
        segs.append(_cut(x, fs_take, T0, ratio, n_take, fs_out, n_out))
    return _xfade_concat(segs, nx)


def preroll_interval(
    take_offset_s: float,
    layout: SourceLayout,
    head_s: float = 0.5,
    trim_s: float = 0.2,
    min_len_s: float = 0.5,
) -> tuple[float, float] | None:
    """Take-time interval before the first chirp: ``(head_s, offset + chirps_s[0] - trim_s)``.

    ``take_offset_s`` maps source time 0 to take time (``speech_start_s`` from
    takes.json, or better ``aligns[0].t1_s - layout.chirps_s[0]``). ``head_s``
    skips the recorder's start-up. None if shorter than ``min_len_s``.
    """
    t1 = take_offset_s + layout.chirps_s[0] - trim_s
    if t1 - head_s < min_len_s:
        return None
    return (float(head_s), float(t1))


def band_level_db(x: np.ndarray, fs: int, lo: float = 300.0, hi: float = 8000.0) -> float:
    """Mean power (dB) of ``x`` in [lo, hi] Hz (4th-order Butterworth, zero phase)."""
    x = np.asarray(x, float)
    nyq = fs / 2
    if hi >= 0.98 * nyq:
        sos = butter(4, lo, btype="highpass", fs=fs, output="sos")
    else:
        sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    return float(10 * np.log10(np.mean(y**2) + 1e-30))


def extract_preroll(
    take: np.ndarray,
    fs_take: int,
    take_offset_s: float,
    layout: SourceLayout,
    gap_noise: np.ndarray,
    fs_out: int = 16000,
    tol_db: float = 3.0,
    ch: int | None = None,
    head_s: float = 0.5,
    trim_s: float = 0.2,
) -> np.ndarray | None:
    """The take's pre-roll at ``fs_out`` if its 300-8000 Hz level is within
    ``tol_db`` of ``gap_noise`` (same channel, at ``fs_out``), else None.

    Pre-roll lies before any chirp, so no drift correction is applied.
    """
    iv = preroll_interval(take_offset_s, layout, head_s=head_s, trim_s=trim_s)
    if iv is None:
        return None
    x = _channel(take, ch)
    a, b = int(round(iv[0] * fs_take)), int(round(iv[1] * fs_take))
    if b > len(x):
        return None
    n_out = int(round((iv[1] - iv[0]) * fs_out))
    y = resample(x[a:b], fs_take, fs_out)
    y = np.pad(y, (0, max(0, n_out - len(y))))[:n_out]
    if abs(band_level_db(y, fs_out) - band_level_db(gap_noise, fs_out)) > tol_db:
        return None
    return y
