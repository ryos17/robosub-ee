"""Per-block chirp alignment, clock drift and 16 kHz sentence cuts (plan Task 2.2).

Every block of the source is framed by two identical 0.25 s LFM chirps
(500 Hz - 8 kHz, -20 dBFS peak), ~65-75 s apart. For one hydrophone channel of
a take, :func:`align_take` finds both chirps of every block by matched
filtering, which gives the take time of the block start (``t1_s``) and the
clock drift between playback and that channel's ADC::

    take_time(tau) = t1 + (tau - c1) * (1 + drift_ppm * 1e-6)      (tau: source time)

The two Daisy boards (ch0/ch1, ch2/ch3) run on independent clocks, so a take is
aligned one channel at a time and nothing is shared across channels.

Detection: the template is the source's own first chirp, band-limited to
``band`` (thruster noise is low-frequency heavy) and resampled to the take
rate; it is matched-filtered inside ``+-search_s`` of the predicted onset
(predicted from the coarse offset and, once known, the previous chirps), and
the onset is the parabolic vertex of the analytic-envelope peak. ``psr_db`` is
the envelope peak over the largest envelope value outside +-``reverb_s``
(the pool's reverberation) inside the search window, i.e. a detection margin.
A chirp below ``min_psr_db`` is retried in a wider window and a higher band.

Fallbacks (recorded in :attr:`BlockAlign.method`):

``chirp``          both chirps detected (the normal case)
``chirp1+drift``   only the first chirp detected; drift = median of the
                   channel's ``chirp`` blocks, ``t2`` extrapolated
``chirp2+drift``   only the second chirp detected; likewise
``speech``         no chirp detected; drift = channel median, offset from a
                   10 ms band-energy envelope cross-correlation of the block's
                   speech (as data/uw_thruster/scripts/measure.py), refined by
                   a band-limited waveform cross-correlation at 16 kHz
``missing``        the block is not in the take (outside the recording, or the
                   playback had stopped); :func:`cut_sentences` skips it

Torch-free.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, correlate, hilbert, sosfiltfilt

from uwse.audio import resample
from uwse.evaluation.align import fine_lag, fractional_resample
from uwse.thruster.layout import SourceLayout

__all__ = ["BlockAlign", "align_take", "source_to_take", "cut_sentences", "sentence_presence",
           "played_sentences", "CHIRP_S"]

CHIRP_S = 0.25
_ENV_HOP = 0.01


@dataclass
class BlockAlign:
    """Take-time onsets (s) of block ``block``'s two chirps on channel ``ch``."""

    block: int
    ch: int
    t1_s: float
    t2_s: float
    drift_ppm: float
    psr_db: float  # min PSR of the two chirps (NaN when no chirp was used)
    method: str = "chirp"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _band(x: np.ndarray, fs: int, lo: float, hi: float, order: int = 6) -> np.ndarray:
    hi = min(hi, 0.45 * fs)
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def _parabolic(y: np.ndarray, i: int) -> float:
    if i <= 0 or i >= len(y) - 1:
        return 0.0
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2.0 * b + c
    return 0.0 if den == 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _channel(take: np.ndarray, ch: int) -> np.ndarray:
    take = np.asarray(take, dtype=np.float64)
    return take[ch] if take.ndim == 2 else take


def _template(source: np.ndarray, fs_src: int, c_s: float, fs_take: int) -> np.ndarray:
    """The source chirp starting exactly at ``c_s`` (fractional cut), at the take rate."""
    n = int(round(CHIRP_S * fs_src))
    tpl = fractional_resample(source, c_s * fs_src + np.arange(n))
    return resample(tpl, fs_src, fs_take)


def _detect(x, fs, tpl_band, band, pred_s, search_s, reverb_s, pick_s=None):
    """Matched filter of one chirp near ``pred_s``; returns (onset_s, psr_db) or None.

    The peak is searched within +-``search_s`` (+-``pick_s`` if given, with the PSR still
    measured over +-``search_s``).
    """
    m = int(round(search_s * fs))
    a = int(round(pred_s * fs)) - m
    b = int(round(pred_s * fs)) + m + len(tpl_band)
    pad = int(0.05 * fs)  # filter edge margin
    lo, hi = max(0, a - pad), min(len(x), b + pad)
    if a >= len(x) or b <= 0 or hi - lo < len(tpl_band) + 2 * pad:
        return None
    seg = _band(x[lo:hi], fs, *band)
    start, end = max(a, 0) - lo, min(b, len(x)) - lo
    seg, off = seg[start:end], lo + start
    if len(seg) <= len(tpl_band) or not np.any(seg):
        return None
    env = np.abs(hilbert(correlate(seg, tpl_band, mode="valid", method="fft")))
    if pick_s is None:
        i = int(np.argmax(env))
    else:
        c = int(round(pred_s * fs)) - off
        p = int(round(pick_s * fs))
        lo_i, hi_i = max(0, c - p), min(len(env), c + p + 1)
        if hi_i <= lo_i:
            return None
        i = lo_i + int(np.argmax(env[lo_i:hi_i]))
    if env[i] <= 0:
        return None
    r = int(round(reverb_s * fs))
    side = env.copy()
    side[max(0, i - r): i + r + 1] = 0.0
    sl = side.max()
    psr = float("inf") if sl <= 0 else float(20 * np.log10(env[i] / sl))
    return (off + i + _parabolic(env, i)) / fs, psr


def _mf_env_at(x, fs, tpl_band, band, t_c, half_s):
    """Matched-filter envelope for onsets in [t_c - half_s, t_c + half_s] (integer take grid)."""
    i_c = int(round(t_c * fs))
    m = int(round(half_s * fs))
    pad = int(0.05 * fs)
    a, b = i_c - m, i_c + m + len(tpl_band)
    if a - pad < 0 or b + pad > len(x):
        return None
    seg = _band(x[a - pad: b + pad], fs, *band)[pad: pad + (b - a)]
    env = np.abs(hilbert(correlate(seg, tpl_band, mode="valid", method="fft")))
    return env, a / fs


def _refine_by_pattern(x, fs, tpl_band, band, det, good, pre_s=0.005, post_s=0.025,
                       max_shift_s=0.0015, n_iter=3):
    """Re-time detections by cross-correlating each chirp's envelope pattern with the mean one."""
    half = max(pre_s, post_s) + max_shift_s + 0.002
    envs = {}
    for k in good:
        r = _mf_env_at(x, fs, tpl_band, band, det[k][0], half)
        if r is not None:
            envs[k] = r
    if len(envs) < 3:
        return det
    t = {k: det[k][0] for k in envs}
    n_pat = int(round((pre_s + post_s) * fs))
    grid = np.arange(n_pat) - int(round(pre_s * fs))
    msh = int(round(max_shift_s * fs))

    def pattern(k, tk):
        env, t0 = envs[k]
        return fractional_resample(env, (tk - t0) * fs + grid)

    # first reference: the strongest chirp's own pattern (a mean over chirps whose argmax sat on
    # different arrivals would be a blur); then the mean of the aligned patterns
    k_best = max(envs, key=lambda k: det[k][1])
    for it in range(n_iter + 1):
        pats = np.array([pattern(k, t[k]) for k in envs])
        pats /= np.linalg.norm(pats, axis=1, keepdims=True) + 1e-30
        ref = pats[list(envs).index(k_best)] if it == 0 else pats.mean(0)
        new = {}
        for k in envs:
            env, t0 = envs[k]
            base = (t[k] - t0) * fs
            ib = int(np.floor(base))
            idx = ib + grid[0] - msh
            win = env[idx: idx + n_pat + 2 * msh] if idx >= 0 else env[:0]
            if len(win) < n_pat + 2 * msh:
                new[k] = t[k]
                continue
            refs = fractional_resample(ref, np.arange(n_pat) - (base - ib))  # ref on env's grid
            c = correlate(win, refs, mode="valid")  # c[j]: env shifted by (j - msh) samples
            j = int(np.argmax(c))
            new[k] = t[k] + (j + _parabolic(c, j) - msh) / fs
        t = new
    # anchor: the peak of the mean pattern (the strongest arrival on average)
    ref = np.mean([pattern(k, t[k]) for k in envs], axis=0)
    i = int(np.argmax(ref))
    off = (grid[i] + _parabolic(ref, i)) / fs
    t = {k: v + off for k, v in t.items()}
    out = list(det)
    for k in envs:
        out[k] = (t[k], det[k][1])
    return out


def _envelope(x: np.ndarray, fs: int) -> np.ndarray:
    y = _band(x, fs, 300.0, 4000.0, order=4)
    h = int(round(_ENV_HOP * fs))
    n = len(y) // h
    return np.log10((y[: n * h].reshape(n, h) ** 2).mean(1) + 1e-20)


def _z(a: np.ndarray) -> np.ndarray:
    a = a - np.median(a)
    return a / (np.std(a) + 1e-12)


def _take_segment_16k(x, fs, tau0, tau1, t1, c1, r, fs_out):
    """Take audio mapped onto the source grid tau0 + n/fs_out (drift-corrected, at fs_out)."""
    n_out = int(round((tau1 - tau0) * fs_out))
    t_a = t1 + (tau0 - c1) * r
    t_b = t1 + (tau1 - c1) * r
    margin = 0.05
    i0 = max(0, int(np.floor((t_a - margin) * fs)))
    i1 = min(len(x), int(np.ceil((t_b + margin) * fs)) + 1)
    if i1 <= i0:
        return np.zeros(n_out)
    seg = resample(x[i0:i1], fs, fs_out)
    tau = tau0 + np.arange(n_out) / fs_out
    pos = (t1 + (tau - c1) * r - i0 / fs) * fs_out
    return fractional_resample(seg, pos)


def _speech_offset(x, fs, src, fs_src, layout, b, pred_t1, drift_ppm, search_s=2.0):
    """Block start ``t1`` from the block's speech: envelope xcorr then waveform refinement."""
    c1, c2 = layout.block_chirps(b)
    s_lo, s_hi = c1 + CHIRP_S + 0.25, c2 - 0.25  # speech-only part of the block
    r = 1.0 + drift_ppm * 1e-6
    a = int(np.floor((pred_t1 + (s_lo - c1) * r - search_s) * fs))
    z = int(np.ceil((pred_t1 + (s_hi - c1) * r + search_s) * fs))
    if a < 0 or z > len(x):
        return None
    e_take = _z(_envelope(x[a:z], fs))
    e_src = _z(_envelope(src[int(s_lo * fs_src): int(s_hi * fs_src)], fs_src))
    if len(e_take) <= len(e_src):
        return None
    cc = np.correlate(e_take, e_src, mode="valid") / len(e_src)
    k = int(np.argmax(cc))
    if cc[k] < 0.2:  # no speech there (playback stopped / silence)
        return None
    # envelope says: source s_lo is at take time a/fs + k*hop (take hop ~ r*hop; negligible here)
    t1 = a / fs + k * _ENV_HOP - (s_lo - c1) * r
    # waveform refinement at 16 kHz in the 1-6 kHz band, +-15 ms
    fs16 = 16000
    y = _take_segment_16k(x, fs, s_lo, s_hi, t1, c1, r, fs16)
    ref = resample(src[int(s_lo * fs_src): int(s_lo * fs_src) + len(y) * fs_src // fs16], fs_src, fs16)
    m = min(len(y), len(ref))
    lag = fine_lag(_band(y[:m], fs16, 1000.0, 6000.0), _band(ref[:m], fs16, 1000.0, 6000.0),
                   fs16, max_lag_s=0.015, subsample=True)
    return t1 + lag.lag / fs16 * r, float(cc[k])


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def source_to_take(aligns: list[BlockAlign], layout: SourceLayout, tau_s: float, block: int) -> float:
    """Take time (s) of source time ``tau_s`` inside block ``block``."""
    a = next(a for a in aligns if a.block == block)
    c1, _ = layout.block_chirps(block)
    return a.t1_s + (tau_s - c1) * (1.0 + a.drift_ppm * 1e-6)


def align_take(
    take: np.ndarray,
    fs_take: int,
    source: np.ndarray,
    fs_src: int,
    layout: SourceLayout,
    coarse_offset_s: float,
    ch: int,
    *,
    band: tuple[float, float] = (1000.0, 8000.0),
    search_s: float = 0.5,
    wide_search_s: float = 1.5,
    reverb_s: float = 0.05,
    min_psr_db: float = 10.0,
    line_tol_s: float = 0.003,
) -> list[BlockAlign]:
    """Align one channel of a take to the source, block by block.

    ``take`` is one channel (T,) or a (C, T) array (then row ``ch`` is used);
    ``coarse_offset_s`` is the take time of source time 0 (``speech_start_s``
    in takes.json). Returns one :class:`BlockAlign` per block.
    """
    x = _channel(take, ch)
    src = np.asarray(source, dtype=np.float64)
    if src.ndim == 2:
        src = src.mean(0)
    tpl = _template(src, fs_src, layout.chirps_s[0], fs_take)
    bands = [band, (max(band[0], 2000.0), band[1])]
    tpls = {bd: _band(np.concatenate([np.zeros(int(0.02 * fs_take)), tpl, np.zeros(int(0.02 * fs_take))]),
                      fs_take, *bd)[int(0.02 * fs_take): int(0.02 * fs_take) + len(tpl)] for bd in bands}

    # pass 1: every chirp, predicted from the last good one
    n_chirps = len(layout.chirps_s)
    det: list[tuple[float, float] | None] = [None] * n_chirps
    anchor_c, anchor_t, drift = 0.0, coarse_offset_s, 0.0
    for k, c in enumerate(layout.chirps_s):
        pred = anchor_t + (c - anchor_c) * (1.0 + drift * 1e-6)
        best = None
        for bd, w in ((bands[0], search_s), (bands[1], search_s), (bands[0], wide_search_s),
                      (bands[1], wide_search_s)):
            d = _detect(x, fs_take, tpls[bd], bd, pred, w, reverb_s)
            if d is not None and (best is None or d[1] > best[1]):
                best = d
            if best is not None and best[1] >= min_psr_db:
                break
        if best is not None and best[1] >= min_psr_db:
            det[k] = best
            good = [(layout.chirps_s[j], det[j][0]) for j in range(k + 1) if det[j] is not None]
            if len(good) >= 2 and good[-1][0] - good[0][0] > 30.0:
                (ca, ta), (cb, tb) = good[0], good[-1]
                drift = ((tb - ta) / (cb - ca) - 1.0) * 1e6
            anchor_c, anchor_t = c, best[0]

    # pass 1a: clock-line gate. One channel's clock is steady over a take (237 +- 1 ppm on the
    # 2026-12-10 takes), so every chirp onset lies within a fraction of a ms of one line
    # t = a + b*c. A detection more than line_tol_s off that robust (Theil-Sen) line latched
    # onto something else (speech, thruster transient); re-detect it in a narrow window on the
    # line, else drop it.
    good = [k for k in range(n_chirps) if det[k] is not None]
    if len(good) >= 3:
        cs = np.array([layout.chirps_s[k] for k in good])
        ts = np.array([det[k][0] for k in good])
        i, j = np.triu_indices(len(good), 1)
        sl = (ts[j] - ts[i]) / (cs[j] - cs[i])
        b_ = float(np.median(sl))
        a_ = float(np.median(ts - b_ * cs))
        for k in good:
            line = a_ + b_ * layout.chirps_s[k]
            if abs(det[k][0] - line) > line_tol_s:
                d = None
                for bd in bands:
                    dd = _detect(x, fs_take, tpls[bd], bd, line, search_s, reverb_s, pick_s=line_tol_s)
                    if dd is not None and (d is None or dd[1] > d[1]):
                        d = dd
                det[k] = d if d is not None and d[1] >= min_psr_db else None

    # pass 1b: re-detect each chirp with the template stretched by the channel's drift. An LFM
    # matched filter on a time-scaled chirp is biased by range-Doppler coupling (~45 us at
    # 170 ppm, 0.5-8 kHz); the bias is common to both chirps (drift unaffected) but not to t1.
    blk = [((det[2 * b + 1][0] - det[2 * b][0]) / (layout.block_chirps(b)[1] - layout.block_chirps(b)[0])
            - 1.0) * 1e6 for b in range(layout.n_blocks) if det[2 * b] is not None and det[2 * b + 1] is not None]
    dr = float(np.median(blk)) if blk else drift
    rr = 1.0 + dr * 1e-6
    n = int(round(CHIRP_S * fs_src * rr))
    stretched = resample(fractional_resample(src, layout.chirps_s[0] * fs_src + np.arange(n) / rr),
                         fs_src, fs_take)
    z = int(0.02 * fs_take)
    tb = _band(np.concatenate([np.zeros(z), stretched, np.zeros(z)]), fs_take, *band)[z: z + len(stretched)]
    for k in range(n_chirps):
        if det[k] is None:
            continue
        d = _detect(x, fs_take, tb, band, det[k][0], 0.01, min(reverb_s, 0.004))
        if d is not None and abs(d[0] - det[k][0]) < 0.001:
            det[k] = (d[0], det[k][1])

    # pass 1c: multipath-consistent timing. In the pool the matched-filter envelope has several
    # arrivals of similar height (e.g. 0.7 ms apart), and the argmax can jump between them from
    # chirp to chirp (a 0.7 ms jump inside a block reads as 10 ppm of drift). Align the whole
    # envelope pattern (-pat_pre..+pat_post around the peak) of every chirp to the channel's
    # mean pattern instead.
    good = [k for k in range(n_chirps) if det[k] is not None]
    if len(good) >= 3:
        det = _refine_by_pattern(x, fs_take, tb, band, det, good)
    # pass 2: per-block alignment and fallbacks
    out: list[BlockAlign] = []
    chirp_drifts = []
    for b in range(layout.n_blocks):
        d1, d2 = det[2 * b], det[2 * b + 1]
        if d1 is not None and d2 is not None:
            c1, c2 = layout.block_chirps(b)
            dr = ((d2[0] - d1[0]) / (c2 - c1) - 1.0) * 1e6
            chirp_drifts.append(dr)
    med = float(np.median(chirp_drifts)) if chirp_drifts else drift
    for b in range(layout.n_blocks):
        c1, c2 = layout.block_chirps(b)
        d1, d2 = det[2 * b], det[2 * b + 1]
        r = 1.0 + med * 1e-6
        if d1 is not None and d2 is not None:
            dr = ((d2[0] - d1[0]) / (c2 - c1) - 1.0) * 1e6
            out.append(BlockAlign(b, ch, d1[0], d2[0], dr, min(d1[1], d2[1]), "chirp"))
        elif d1 is not None:
            out.append(BlockAlign(b, ch, d1[0], d1[0] + (c2 - c1) * r, med, d1[1], "chirp1+drift"))
        elif d2 is not None:
            out.append(BlockAlign(b, ch, d2[0] - (c2 - c1) * r, d2[0], med, d2[1], "chirp2+drift"))
        else:
            pred = anchor_t + (c1 - anchor_c) * r  # last good chirp, extrapolated
            sp = _speech_offset(x, fs_take, src, fs_src, layout, b, pred, med)
            if sp is None:
                out.append(BlockAlign(b, ch, pred, pred + (c2 - c1) * r, med, float("nan"), "missing"))
            else:
                t1 = sp[0]
                out.append(BlockAlign(b, ch, t1, t1 + (c2 - c1) * r, med, float("nan"), "speech"))
    return out


def cut_sentences(
    take: np.ndarray,
    fs_take: int,
    aligns: list[BlockAlign],
    layout: SourceLayout,
    fs_out: int = 16000,
    pad_s: float = 0.25,
) -> dict[int, np.ndarray]:
    """Cut every sentence of the aligned blocks: source interval [start-pad, end+pad].

    The cut is on the source time grid (drift-corrected per block) at ``fs_out``;
    sample n is take time ``t1 + (start - pad + n/fs_out - c1) * (1 + drift)``.
    Blocks with method ``missing`` and sentences running past the end of the
    take are skipped. ``take`` is (T,) or (C, T) (row ``aligns[0].ch``).
    """
    if not aligns:
        return {}
    x = _channel(take, aligns[0].ch)
    by_block = {a.block: a for a in aligns}
    out: dict[int, np.ndarray] = {}
    for s in layout.sentences:
        a = by_block.get(s.block)
        if a is None or a.method == "missing":
            continue
        c1, _ = layout.block_chirps(s.block)
        r = 1.0 + a.drift_ppm * 1e-6
        tau0, tau1 = s.start_s - pad_s, s.end_s + pad_s
        if a.t1_s + (tau1 - c1) * r > len(x) / fs_take or a.t1_s + (tau0 - c1) * r < 0:
            continue
        out[s.idx] = _take_segment_16k(x, fs_take, tau0, tau1, a.t1_s, c1, r, fs_out)
    return out


def sentence_presence(
    take: np.ndarray,
    fs_take: int,
    aligns: list[BlockAlign],
    layout: SourceLayout,
    source: np.ndarray,
    fs_src: int,
    pad_s: float = 0.25,
) -> dict[int, float]:
    """Per sentence: correlation of the cut's 10 ms band-energy envelope with the source's.

    Computed on each half of the sentence and the smaller value returned, so a sentence whose
    playback stopped part-way scores low. About 0.7-1.0 on the clean take, 0.1-0.4 under
    thruster noise, ~0 where nothing was played.
    """
    fs16 = 16000
    cuts = cut_sentences(take, fs_take, aligns, layout, fs16, pad_s)
    src = np.asarray(source, dtype=np.float64)
    if src.ndim == 2:
        src = src.mean(0)
    out = {}
    for s in layout.sentences:
        if s.idx not in cuts:
            continue
        y = cuts[s.idx]
        a = int(round((s.start_s - pad_s) * fs_src))
        ref = resample(src[max(0, a): a + int(round(len(y) * fs_src / fs16))], fs_src, fs16)
        m = min(len(y), len(ref))
        ey, er = _envelope(y[:m], fs16), _envelope(ref[:m], fs16)
        h = len(ey) // 2
        out[s.idx] = float(min(np.mean(_z(ey[:h]) * _z(er[:h])), np.mean(_z(ey[h:]) * _z(er[h:]))))
    return out


def played_sentences(
    presences: list[dict[int, float]],
    aligns: list[list[BlockAlign]],
    layout: SourceLayout,
    ratio: float = 0.3,
) -> set[int]:
    """Sentences that were played in full, from all channels of one take.

    Playback reached at least the latest chirp detected on any channel, so every sentence
    ending before it was played. After it playback may have stopped: walking forward in
    time, a sentence counts as played while its channel-mean presence is at least ``ratio``
    times the median presence of the chirp-verified sentences; the first one below that
    ends playback (it stops once). Sentences in ``missing`` blocks are never played.
    """
    last_chirp = -np.inf
    for al in aligns:
        for a in al:
            c1, c2 = layout.block_chirps(a.block)
            if a.method in ("chirp", "chirp2+drift"):
                last_chirp = max(last_chirp, c2)
            elif a.method == "chirp1+drift":
                last_chirp = max(last_chirp, c1)
    gone = {a.block for al in aligns for a in al if a.method == "missing"}
    score = {s.idx: float(np.mean([p.get(s.idx, 0.0) for p in presences])) for s in layout.sentences}
    ref = [score[s.idx] for s in layout.sentences if s.end_s < last_chirp]
    thr = ratio * float(np.median(ref)) if ref else np.inf
    played: set[int] = set()
    stopped = False
    for s in sorted(layout.sentences, key=lambda s: s.start_s):
        if s.end_s < last_chirp:
            played.add(s.idx)
        elif stopped or s.block in gone or score[s.idx] < thr:
            stopped = True
        else:
            played.add(s.idx)
    return played
