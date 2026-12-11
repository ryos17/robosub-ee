"""Prepare the thruster-noise study's data (plan Task 2.5).

    python scripts/prepare.py --data data/uw_thruster --out data/prepared

Reads the source (48 kHz) and the three takes (4 channels each, 96 kHz) and writes, under
``--out`` (layout described in data/README.md):

    alignment.json                 every BlockAlign (3 takes x 4 ch x 8 blocks) + played sentences
    cuts/{take}/ch{c}/{idx:02d}.wav 16 kHz float sentence cuts, 0.25 s padding each side
    cuts/index.jsonl               one row per cut (take, level, ch, idx, block, side, ..., lag_samples)
    irs/ch{c}.wav, irs/fit.json    pool IR per channel from the clean take, train side only
    noise/{L1,L2}_ch{c}.wav, noise/stats.json   thruster noise from train-side gaps (+ pre-roll)
    snr.json                       per-take per-channel test-side SNR

Every channel is aligned on its own (two Daisy boards with independent clocks). Torch-free.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict

import numpy as np
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uwse.audio import load, resample, save  # noqa: E402
from uwse.evaluation.align import fine_lag  # noqa: E402

FS = 16000
PAD_S = 0.25
IR_TAIL_S = 0.75  # IR estimation: cut runs to end + 0.75 s so the 0.5 s IR tail is inside y
IR_TAPS_S = 0.5
IR_PRE_S = 0.01
TAKES = {"clean_nothruster": "clean", "L1_pwm1367": "L1", "L2_pwm1313": "L2"}
CHANNELS = (0, 1, 2, 3)
LAG_BAND = (300.0, 4000.0)
SNR_BAND = (300.0, 8000.0)


# ---------------------------------------------------------------------------
# helpers (unit-tested in tests/test_prepare.py)
# ---------------------------------------------------------------------------
def bandpass(x: np.ndarray, fs: int, lo: float | None, hi: float | None, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass; ``hi`` at/above 0.98 Nyquist means high-pass only."""
    x = np.asarray(x, float)
    if lo is None and hi is None:
        return x
    nyq = fs / 2
    if hi is None or hi >= 0.98 * nyq:
        sos = butter(order, lo, btype="highpass", fs=fs, output="sos")
    elif lo is None:
        sos = butter(order, hi, btype="lowpass", fs=fs, output="sos")
    else:
        sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def band_lag(y: np.ndarray, ref: np.ndarray, fs: int, max_lag_s: float = 0.02,
             band: tuple[float, float] = LAG_BAND) -> dict:
    """Integer lag of ``y`` against ``ref`` (positive: ``y`` is late), on band-limited copies.

    The reference lines up with ``y`` when shifted by ``+lag_samples``
    (``ref_aligned[n] = ref[n - lag_samples]``).
    """
    n = min(len(y), len(ref))
    yb = bandpass(y[:n], fs, *band)
    rb = bandpass(ref[:n], fs, *band)
    r = fine_lag(yb, rb, fs=fs, max_lag_s=max_lag_s)
    return {"lag_samples": int(r.lag_int), "lag_psr_db": float(r.psr_db), "lag_peak": float(r.peak)}


def shift_ref(ref: np.ndarray, lag: int, n_out: int) -> np.ndarray:
    """``out[n] = ref[n - lag]``, zero outside, length ``n_out``."""
    out = np.zeros(n_out)
    src0, dst0 = max(0, -lag), max(0, lag)
    m = min(len(ref) - src0, n_out - dst0)
    if m > 0:
        out[dst0: dst0 + m] = ref[src0: src0 + m]
    return out


def active_mask(clean: np.ndarray, fs: int, frame_s: float = 0.02, rel_db: float = -30.0) -> np.ndarray:
    """Per-sample mask of the frames whose power is within ``rel_db`` of the loudest frame."""
    clean = np.asarray(clean, float)
    h = max(1, int(round(frame_s * fs)))
    nf = int(math.ceil(len(clean) / h))
    pad = np.pad(clean, (0, nf * h - len(clean)))
    e = np.mean(pad.reshape(nf, h) ** 2, axis=1)
    thr = np.max(e) * 10 ** (rel_db / 10) if len(e) else np.inf
    return np.repeat(e > thr, h)[: len(clean)]


def active_snr_db(noisy: list[np.ndarray], clean: list[np.ndarray], noise: np.ndarray, fs: int,
                  lo: float | None = SNR_BAND[0], hi: float | None = SNR_BAND[1],
                  clean_ref: bool = False) -> float:
    """SNR (dB) over the speech-active samples of ``noisy`` (mask from the aligned ``clean``).

    Speech power = pooled active power of ``noisy`` minus the noise power of ``noise`` (a
    noise-only recording of the same channel); SNR = speech power / noise power. With
    ``clean_ref`` the speech power is the clean cuts' active power instead (as takes.json).
    """
    pn = float(np.mean(bandpass(noise, fs, lo, hi) ** 2))
    num = den = 0.0
    for y, c in zip(noisy, clean):
        m = min(len(y), len(c))
        mask = active_mask(c[:m], fs)
        src = c[:m] if clean_ref else y[:m]
        sb = bandpass(src, fs, lo, hi)
        num += float(np.sum(sb[mask] ** 2))
        den += float(np.sum(mask))
    pa = num / max(den, 1.0)
    ps = pa if clean_ref else pa - pn
    if ps <= 0:
        return float("-inf")
    return float(10 * np.log10(ps / pn))


def xfade_concat(segs: list[np.ndarray], nx: int) -> np.ndarray:
    """Concatenate with an ``nx``-sample equal-power crossfade (uncorrelated noise)."""
    segs = [np.asarray(s, float) for s in segs if s is not None and len(s)]
    if not segs:
        return np.zeros(0)
    w = np.sin(0.5 * np.pi * (np.arange(nx) + 0.5) / nx) if nx > 0 else np.zeros(0)
    out = segs[0].copy()
    for s in segs[1:]:
        if nx > 0:
            out[-nx:] = out[-nx:] * w[::-1] + s[:nx] * w
            out = np.concatenate([out, s[nx:]])
        else:
            out = np.concatenate([out, s])
    return out


def level_db(x: np.ndarray, fs: int, band: tuple[float, float] = SNR_BAND) -> float:
    return float(10 * np.log10(np.mean(bandpass(x, fs, *band) ** 2) + 1e-30))


def _clean_json(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, np.generic):
        return _clean_json(o.item())
    return o


def _dump(obj, path: str) -> None:
    with open(path, "w") as f:
        json.dump(_clean_json(obj), f, indent=1)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/uw_thruster")
    ap.add_argument("--out", default="data/prepared")
    args = ap.parse_args(argv)

    from uwse.thruster.align import align_take, cut_sentences, played_sentences, sentence_presence
    from uwse.thruster.irs import estimate_ir_multi, fit_error_db
    from uwse.thruster.layout import load_layout
    from uwse.thruster.noisebank import extract_noise, extract_preroll, gap_intervals

    D, O = args.data, args.out
    layout = load_layout(os.path.join(D, "source", "speech_10min.json"))
    src, fs_src = load(os.path.join(D, "source", "speech_10min.wav"))
    if src.ndim == 2:
        src = src.mean(0)
    src16 = resample(src, fs_src, FS)
    takes_meta = json.load(open(os.path.join(D, "recordings", "takes.json")))
    for sub in ("cuts", "irs", "noise"):
        os.makedirs(os.path.join(O, sub), exist_ok=True)
    sent = {s.idx: s for s in layout.sentences}
    train_iv = gap_intervals(layout, "train", source=src)
    test_iv_all = gap_intervals(layout, "test", source=src)

    alignment: dict = {}
    clean_cuts: dict[int, dict[int, np.ndarray]] = {}
    rows: list[dict] = []
    noise_stats: dict = {}
    snr: dict = {}
    fit: dict = {}

    for take, level in tqdm(TAKES.items(), desc="takes"):
        off = float(takes_meta[take]["speech_start_s"])
        xs, aligns, cuts, pres = {}, {}, {}, {}
        for ch in tqdm(CHANNELS, desc=f"{level} align", leave=False):
            x, fs = load(os.path.join(D, "recordings", take, f"{take}_ch{ch}.wav"))
            xs[ch] = x.astype(np.float32)
            aligns[ch] = align_take(x, fs, src, fs_src, layout, off, ch)
            cuts[ch] = cut_sentences(x, fs, aligns[ch], layout, FS, PAD_S)
            pres[ch] = sentence_presence(x, fs, aligns[ch], layout, src, fs_src, PAD_S)
            del x
        played = played_sentences([pres[c] for c in CHANNELS], [aligns[c] for c in CHANNELS], layout)
        not_played = [s.start_s for s in layout.sentences if s.idx not in played]
        stop_tau = min(not_played) if not_played else math.inf
        test_iv = [iv for iv in test_iv_all if iv[1] <= stop_tau]
        alignment[take] = {
            "level": level, "speech_start_s": off, "fs_take": fs,
            "played": sorted(played), "playback_stop_source_s": stop_tau,
            "channels": {str(c): [asdict(a) for a in aligns[c]] for c in CHANNELS},
        }

        snr[take] = {}
        for ch in tqdm(CHANNELS, desc=f"{level} write", leave=False):
            x = xs[ch].astype(np.float64)
            by_block = {a.block: a for a in aligns[ch]}
            d = os.path.join(O, "cuts", take, f"ch{ch}")
            os.makedirs(d, exist_ok=True)
            if level == "clean":
                clean_cuts[ch] = cuts[ch]
            test_noisy, test_clean = [], []
            for idx, y in tqdm(sorted(cuts[ch].items()), desc=f"{level} ch{ch} cuts", leave=False):
                s = sent[idx]
                a = by_block[s.block]
                rel = os.path.join("cuts", take, f"ch{ch}", f"{idx:02d}.wav")
                save(os.path.join(O, rel), y, FS, subtype="FLOAT")
                if level == "clean":
                    lg = {"lag_samples": 0, "lag_psr_db": float("nan"), "lag_peak": 1.0}
                elif idx in clean_cuts.get(ch, {}):
                    lg = band_lag(y, clean_cuts[ch][idx], FS)
                else:
                    lg = {"lag_samples": 0, "lag_psr_db": float("nan"), "lag_peak": float("nan")}
                rows.append({
                    "take": take, "level": level, "ch": ch, "idx": idx, "block": s.block,
                    "side": layout.side(idx), "item_id": s.item_id, "text": s.text, "path": rel,
                    "drift_ppm": a.drift_ppm, "method": a.method, "psr_db": a.psr_db,
                    "played": idx in played, "presence": pres[ch].get(idx), **lg,
                })
                if layout.side(idx) == "test" and idx in played and idx in clean_cuts.get(ch, {}):
                    test_noisy.append(y)
                    test_clean.append(shift_ref(clean_cuts[ch][idx], lg["lag_samples"], len(y)))

            # noise: train gaps (+ pre-roll), test gaps for information
            nx = int(round(0.01 * FS))
            gap_tr = extract_noise(x, fs, aligns[ch], layout, ch, FS, "train", intervals=train_iv)
            gap_te = extract_noise(x, fs, aligns[ch], layout, ch, FS, "test", intervals=test_iv)
            if level != "clean":
                pre = extract_preroll(x, fs, aligns[ch][0].t1_s - layout.chirps_s[0], layout, gap_tr, FS)
                noise = xfade_concat([pre, gap_tr], nx) if pre is not None else gap_tr
                save(os.path.join(O, "noise", f"{level}_ch{ch}.wav"), noise, FS, subtype="FLOAT")
                noise_stats[f"{level}_ch{ch}"] = {
                    "path": f"noise/{level}_ch{ch}.wav", "seconds": len(noise) / FS,
                    "gap_seconds": len(gap_tr) / FS,
                    "preroll_seconds": 0.0 if pre is None else len(pre) / FS,
                    "level_dbfs_300_8000": level_db(noise, FS),
                    "test_gap_seconds": len(gap_te) / FS,
                    "test_gap_level_dbfs_300_8000": level_db(gap_te, FS),
                }
            snr[take][str(ch)] = {
                "n_sentences": len(test_noisy),
                "noise_level_dbfs": level_db(gap_te, FS),
                "snr_db": active_snr_db(test_noisy, test_clean, gap_te, FS),
                "snr_cleanref_db": active_snr_db(test_noisy, test_clean, gap_te, FS, clean_ref=True),
            }

            # IR from the clean take, train side only
            if level == "clean":
                long = cut_sentences(x, fs, aligns[ch], layout, FS, IR_TAIL_S)
                trim = int(round((IR_TAIL_S - PAD_S) * FS))
                pairs = {}
                for idx, yl in long.items():
                    s = sent[idx]
                    a0 = int(round((s.start_s - PAD_S) * FS))
                    yy = yl[trim:]
                    xx = src16[a0: a0 + len(yy)]
                    m = min(len(xx), len(yy))
                    pairs[idx] = (xx[:m], yy[:m])
                tr = [i for i in pairs if layout.side(i) == "train" and i in played]
                te = [i for i in pairs if layout.side(i) == "test" and i in played]
                h = estimate_ir_multi([pairs[i] for i in tr], FS, int(IR_TAPS_S * FS), pre_s=IR_PRE_S)
                save(os.path.join(O, "irs", f"ch{ch}.wav"), h, FS, subtype="FLOAT")
                ftr = [fit_error_db(*pairs[i], h, FS, pre_s=IR_PRE_S) for i in tr]
                fte = [fit_error_db(*pairs[i], h, FS, pre_s=IR_PRE_S) for i in te]
                fall = {i: fit_error_db(*pairs[i], h, FS, pre_s=IR_PRE_S) for i in pairs if i in played}
                by_blk = {str(b): float(np.median([v for i, v in fall.items() if sent[i].block == b]))
                          for b in sorted({sent[i].block for i in fall})}
                pk = int(np.argmax(np.abs(h)))
                fit[f"ch{ch}"] = {
                    "path": f"irs/ch{ch}.wav", "n_taps": len(h), "lag0_index": int(round(IR_PRE_S * FS)),
                    "peak_index": pk, "peak_delay_ms": (pk - round(IR_PRE_S * FS)) / FS * 1e3,
                    "train_n": len(tr), "train_fit_db_median": float(np.median(ftr)),
                    "train_fit_db_mean": float(np.mean(ftr)), "train_fit_db_max": float(np.max(ftr)),
                    "test_n": len(te), "test_fit_db_median": float(np.median(fte)) if fte else None,
                    "test_fit_db_mean": float(np.mean(fte)) if fte else None,
                    "fit_db_median_by_block": by_blk,
                }
            del x
        del xs

    with open(os.path.join(O, "cuts", "index.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(_clean_json(r)) + "\n")
    _dump(alignment, os.path.join(O, "alignment.json"))
    _dump(fit, os.path.join(O, "irs", "fit.json"))
    _dump(noise_stats, os.path.join(O, "noise", "stats.json"))
    for take in snr:
        snr[take]["takes_json_mean_snr_db"] = takes_meta[take]["mean_snr_dB"]
        snr[take]["takes_json_snr_db"] = [c["snr_dB"] for c in takes_meta[take]["channels"]]
    _dump(snr, os.path.join(O, "snr.json"))

    # ---- checks ----
    print(f"\ncuts: {len(rows)} rows (3 takes x 4 ch x 68 = 816 if every sentence were cuttable); "
          f"played: " + ", ".join(f"{TAKES[t]} {len(alignment[t]['played'])}" for t in TAKES))
    for t in TAKES:
        n_t = sum(r["take"] == t for r in rows)
        print(f"  {TAKES[t]}: {n_t} cuts, idx {min(r['idx'] for r in rows if r['take'] == t)}-"
              f"{max(r['idx'] for r in rows if r['take'] == t)}")
    print("IR fit (clean take; dB, median train / test):")
    for k, v in fit.items():
        print(f"  {k}: train {v['train_fit_db_median']:6.2f} (n={v['train_n']}, max {v['train_fit_db_max']:.2f})"
              f"  test {v['test_fit_db_median']:6.2f} (n={v['test_n']})  peak {v['peak_delay_ms']:.2f} ms"
              f"  by block " + " ".join(f"{b}:{x:.1f}" for b, x in v["fit_db_median_by_block"].items()))
    print("noise (s, 300-8000 Hz dBFS; test gaps for info):")
    for k, v in noise_stats.items():
        print(f"  {k}: {v['seconds']:6.1f} s (pre-roll {v['preroll_seconds']:.1f}) {v['level_dbfs_300_8000']:6.1f} dBFS"
              f"  | test {v['test_gap_seconds']:5.1f} s {v['test_gap_level_dbfs_300_8000']:6.1f} dBFS")
    lags = np.array([r["lag_samples"] for r in rows if r["level"] != "clean" and r["played"]])
    if len(lags):
        a = np.abs(lags) / FS * 1e3
        print(f"lag (noisy vs clean, played, n={len(lags)}): median {np.median(lags):.0f} smp, "
              f"|lag| p50 {np.percentile(a, 50):.2f} ms p90 {np.percentile(a, 90):.2f} ms max {a.max():.2f} ms, "
              f"<5 ms {np.mean(a < 5) * 100:.1f}%, at window edge {np.mean(a >= 19.9) * 100:.1f}%")
        for lv in ("L1", "L2"):
            for ch in CHANNELS:
                l = np.array([r["lag_samples"] for r in rows if r["level"] == lv and r["ch"] == ch and r["played"]])
                print(f"  {lv} ch{ch}: median {np.median(l):+.0f} smp, IQR {np.percentile(l, 25):+.0f}..{np.percentile(l, 75):+.0f}, "
                      f"min {l.min():+d} max {l.max():+d}")
    print("test-side SNR (dB; power-subtracted / clean-ref like takes.json / takes.json):")
    for t in TAKES:
        tj = snr[t]["takes_json_snr_db"]
        vals = [snr[t][str(c)] for c in CHANNELS]
        print(f"  {TAKES[t]}: " + "  ".join(f"ch{c} {v['snr_db']:+.1f}/{v['snr_cleanref_db']:+.1f}/{tj[c]:+.1f}"
                                          for c, v in zip(CHANNELS, vals))
              + f"  | mean {np.mean([v['snr_db'] for v in vals]):+.1f}/{np.mean([v['snr_cleanref_db'] for v in vals]):+.1f}"
                f"/{snr[t]['takes_json_mean_snr_db']:+.1f}")


if __name__ == "__main__":
    main()
