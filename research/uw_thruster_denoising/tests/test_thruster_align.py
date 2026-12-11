"""Tests for uwse.thruster.align (plan Task 2.2)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from uwse.audio import resample
from uwse.evaluation.align import fine_lag, fractional_resample, lfm_chirp_at
from uwse.thruster.align import (BlockAlign, align_take, cut_sentences, played_sentences,
                                 sentence_presence, source_to_take)
from uwse.thruster.layout import Sentence, SourceLayout, load_layout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "uw_thruster")
SRC_JSON = os.path.join(DATA, "source", "speech_10min.json")
needs_data = pytest.mark.skipif(not os.path.exists(SRC_JSON), reason="data/uw_thruster absent")

FS_SRC, FS_TAKE = 48000, 96000
DELAY, DRIFT = 1.234, 170.0


def _synthetic(rng):
    """Two-chirp source (10 s apart) with speech-like noise between, and a drifted noisy take."""
    dur = 12.0
    n = int(dur * FS_SRC)
    t = np.arange(n) / FS_SRC
    chirps = (0.5, 10.5)
    src = np.zeros(n)
    for c in chirps:
        src += 0.1 * lfm_chirp_at(t - c)
    sos = butter(6, (300, 6000), btype="bandpass", fs=FS_SRC, output="sos")
    sp = sosfilt(sos, rng.standard_normal(n)) * (np.sin(2 * np.pi * 3 * t) > 0)
    sp *= ((t > 1.25) & (t < 9.75))
    src += 0.03 * sp / np.sqrt(np.mean(sp[sp != 0] ** 2))
    layout = SourceLayout(FS_SRC, dur, (Sentence(0, 0, 1.25, 4.5, "a", "x"),
                                        Sentence(1, 0, 5.5, 9.75, "b", "y")), chirps)
    # take time t' maps to source time (t' - DELAY) / (1 + DRIFT): a +DRIFT ppm clock, delayed
    r = 1.0 + DRIFT * 1e-6
    n_take = int((dur + DELAY + 0.5) * FS_TAKE)
    tt = np.arange(n_take) / FS_TAKE
    clean = fractional_resample(src, (tt - DELAY) / r * FS_SRC)
    chirp_pow = np.mean((0.1 * lfm_chirp_at(np.arange(12000) / FS_SRC)) ** 2)
    take = clean + rng.standard_normal(n_take) * np.sqrt(chirp_pow * 0.1)  # -10 dB re chirps
    return src, take, layout, r, clean


def test_synthetic_recovers_delay_and_drift(rng):
    src, take, layout, r, _ = _synthetic(rng)
    al = align_take(take, FS_TAKE, src, FS_SRC, layout, coarse_offset_s=1.2, ch=3)
    assert len(al) == 1 and isinstance(al[0], BlockAlign)
    a = al[0]
    assert a.block == 0 and a.ch == 3 and a.method == "chirp"
    assert abs(a.t1_s - (DELAY + 0.5 * r)) < 1e-4
    assert abs(a.t2_s - (DELAY + 10.5 * r)) < 1e-4
    assert abs(a.t1_s - (DELAY + 0.5 * r)) < 1e-5  # no LFM range-Doppler bias
    assert abs(a.drift_ppm - DRIFT) < 5.0
    assert a.psr_db > 10.0
    # source_to_take maps source time to take time
    assert abs(source_to_take(al, layout, 5.0, 0) - (DELAY + 5.0 * r)) < 1e-4


def test_synthetic_cut_matches_source(rng):
    # align on the noisy take, cut the same take without noise: tests the cut geometry
    src, take, layout, _, clean = _synthetic(rng)
    al = align_take(take, FS_TAKE, src, FS_SRC, layout, coarse_offset_s=1.2, ch=0)
    cuts = cut_sentences(clean, FS_TAKE, al, layout, fs_out=16000, pad_s=0.25)
    assert sorted(cuts) == [0, 1]
    src16 = resample(src, FS_SRC, 16000)
    for s in layout.sentences:
        a, b = int(round((s.start_s - 0.25) * 16000)), int(round((s.end_s + 0.25) * 16000))
        ref = src16[a:b]
        y = cuts[s.idx]
        assert abs(len(y) - len(ref)) <= 1
        m = min(len(y), len(ref))
        rho = np.dot(y[:m], ref[:m]) / np.sqrt(np.dot(y[:m], y[:m]) * np.dot(ref[:m], ref[:m]))
        assert rho > 0.99, rho
        assert abs(fine_lag(y[:m], ref[:m], 16000, subsample=True).lag) < 0.1  # < 6 us


def test_multichannel_take_selects_channel(rng):
    src, take, layout, _, _ = _synthetic(rng)
    two = np.stack([np.zeros_like(take), take])
    al = align_take(two, FS_TAKE, src, FS_SRC, layout, coarse_offset_s=1.2, ch=1)
    assert abs(al[0].drift_ppm - DRIFT) < 5.0
    cuts = cut_sentences(two, FS_TAKE, al, layout)
    assert np.std(cuts[0]) > 0


def _two_block(rng, paths=((0.0, 1.0),), stop_s=None, snr_db=-10.0, drop_chirps=()):
    """Two blocks (4 chirps) of speech-like noise; take through a sparse multipath channel."""
    dur = 24.0
    n = int(dur * FS_SRC)
    t = np.arange(n) / FS_SRC
    chirps = (0.5, 10.5, 12.5, 22.5)
    src = np.zeros(n)
    for c in chirps:
        src += 0.1 * lfm_chirp_at(t - c)
    sos = butter(6, (300, 6000), btype="bandpass", fs=FS_SRC, output="sos")
    # syllable-like on/off with random lengths (a periodic gate would make the envelope
    # cross-correlation ambiguous)
    gate = np.repeat(rng.random(int(dur * 5) + 1) > 0.4, FS_SRC // 5)[:n]
    sp = sosfilt(sos, rng.standard_normal(n)) * gate
    sp *= ((t > 1.25) & (t < 9.75)) | ((t > 13.25) & (t < 21.75))
    src += 0.03 * sp / np.sqrt(np.mean(sp[sp != 0] ** 2))
    sents = (Sentence(0, 0, 1.25, 4.5, "a", "x"), Sentence(1, 0, 5.5, 9.75, "b", "y"),
             Sentence(2, 1, 13.25, 17.0, "c", "z"), Sentence(3, 1, 18.0, 21.75, "d", "w"))
    layout = SourceLayout(FS_SRC, dur, sents, chirps)
    played = src.copy()
    for k in drop_chirps:
        played -= 0.1 * lfm_chirp_at(t - chirps[k])
    if stop_s is not None:
        played[int(stop_s * FS_SRC):] = 0.0
    r = 1.0 + DRIFT * 1e-6
    tt = np.arange(int((dur + DELAY + 0.5) * FS_TAKE)) / FS_TAKE
    # a gain may be a (start, end) pair: it changes linearly over the take (a moving reflector)
    gain = lambda g: (g[0] + (g[1] - g[0]) * tt / tt[-1]) if isinstance(g, tuple) else g  # noqa: E731
    take = sum(gain(g) * fractional_resample(played, (tt - DELAY - d) / r * FS_SRC) for d, g in paths)
    chirp_pow = np.mean((0.1 * lfm_chirp_at(np.arange(12000) / FS_SRC)) ** 2)
    take = take + rng.standard_normal(len(tt)) * np.sqrt(chirp_pow * 10 ** (snr_db / 10))
    return src, take, layout, r


def test_multipath_drift_is_consistent(rng):
    # two arrivals 0.7 ms apart whose heights cross during the take: the argmax jumps from
    # one to the other; the drift and t1 must not
    src, take, layout, r = _two_block(rng, paths=((0.0, 1.0), (0.0007, (0.9, 1.1)), (0.004, 0.5)),
                                      snr_db=0.0)
    al = align_take(take, FS_TAKE, src, FS_SRC, layout, coarse_offset_s=1.2, ch=0)
    assert [a.method for a in al] == ["chirp", "chirp"]
    for a in al:
        assert abs(a.drift_ppm - DRIFT) < 1.0, a
    # both blocks anchored on the same arrival: t1 follows one clock line
    pred = al[0].t1_s + (12.5 - 0.5) * r
    assert abs(al[1].t1_s - pred) < 2e-5


def test_playback_stop_detected(rng):
    # playback stops inside sentence 3 (block 1): chirp 4 missing, sentence 3 not played
    src, take, layout, r = _two_block(rng, stop_s=19.0, snr_db=-10.0)
    al = align_take(take, FS_TAKE, src, FS_SRC, layout, coarse_offset_s=1.2, ch=0)
    assert [a.method for a in al] == ["chirp", "chirp1+drift"]
    assert abs(al[1].drift_ppm - al[0].drift_ppm) < 1e-9
    pres = sentence_presence(take, FS_TAKE, al, layout, src, FS_SRC)
    assert sorted(pres) == [0, 1, 2, 3]
    assert played_sentences([pres], [al], layout) == {0, 1, 2}


def test_speech_fallback_when_block_chirps_absent(rng):
    # block 1's chirps not played: offset from the speech, drift from block 0
    src, take, layout, r = _two_block(rng, drop_chirps=(2, 3), snr_db=-10.0)
    al = align_take(take, FS_TAKE, src, FS_SRC, layout, coarse_offset_s=1.2, ch=0)
    assert [a.method for a in al] == ["chirp", "speech"]
    assert abs(al[1].t1_s - (DELAY + 12.5 * r)) < 2e-4
    assert al[1].drift_ppm == al[0].drift_ppm


# ---------------------------------------------------------------------------
# Real data: alignment table (prints; asserts only what the data supports)
# ---------------------------------------------------------------------------
TAKES = ("clean_nothruster", "L1_pwm1367", "L2_pwm1313")


def _load_real(take, ch):
    from uwse.audio import load

    x, fs = load(os.path.join(DATA, "recordings", take, f"{take}_ch{ch}.wav"))
    return x, fs


@needs_data
@pytest.mark.slow
def test_real_alignment_table():
    """Real takes: every channel aligned on its own (two boards, two clocks).

    Found on 2026-12-10: in all three takes the playback stopped ~0.7 s into sentence 58
    (source ~476.5 s), so block 6's second chirp and all of block 7 are absent. Sentences
    0-57 are played in every take.
    """
    from uwse.audio import load

    layout = load_layout(SRC_JSON)
    src, fs_src = load(os.path.join(DATA, "source", "speech_10min.wav"))
    takes = json.load(open(os.path.join(DATA, "recordings", "takes.json")))
    print("\ntake              ch blk        t1_s  drift_ppm  psr_db method")
    for take in TAKES:
        als, pres = [], []
        for ch in range(4):
            x, fs = _load_real(take, ch)
            al = align_take(x, fs, src, fs_src, layout, takes[take]["speech_start_s"], ch)
            assert len(al) == 8
            for a in al:
                print(f"{take:17s} {ch}  {a.block}  {a.t1_s:10.4f}  {a.drift_ppm:9.2f}  {a.psr_db:6.1f} {a.method}")
            d = np.array([a.drift_ppm for a in al if a.method == "chirp"])
            assert len(d) >= 5 and np.ptp(d) < 20.0, d  # L2 ch0 block 0: one chirp too weak
            assert np.all((d > 100) & (d < 400)), d
            if take != "L2_pwm1313":
                assert all(a.psr_db > 10.0 for a in al if a.method == "chirp")
            als.append(al)
            pres.append(sentence_presence(x, fs, al, layout, src, fs_src))
        played = played_sentences(pres, als, layout)
        print(f"{take}: played {len(played)} sentences, last {max(played)}")
        assert played == set(range(58)), sorted(played)
