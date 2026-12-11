import os

import numpy as np
import pytest

from uwse.thruster.align import BlockAlign
from uwse.thruster.layout import Sentence, SourceLayout, load_layout
from uwse.thruster.noisebank import (
    band_level_db,
    extract_noise,
    extract_preroll,
    gap_intervals,
    preroll_interval,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_JSON = os.path.join(ROOT, "data/uw_thruster/source/speech_10min.json")
SRC_WAV = os.path.join(ROOT, "data/uw_thruster/source/speech_10min.wav")
need_data = pytest.mark.skipif(not os.path.exists(SRC_JSON), reason="data/ absent")
CHIRP = 0.25


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _check_clean(layout, ivs, blocks):
    sent = [(s.start_s, s.end_s) for s in layout.sentences]
    chirps = [(c, c + CHIRP) for c in layout.chirps_s]
    lo = layout.block_chirps(blocks[0])[0] + CHIRP
    hi = layout.block_chirps(blocks[-1])[1]
    prev = -np.inf
    for iv in ivs:
        assert iv[0] < iv[1] and iv[0] >= prev
        prev = iv[1]
        assert lo <= iv[0] and iv[1] <= hi
        assert not any(_overlaps(iv, s) for s in sent), iv
        assert not any(_overlaps(iv, c) for c in chirps), iv


@need_data
def test_gap_intervals_real_layout_train():
    L = load_layout(SRC_JSON)
    ivs = gap_intervals(L, "train")
    _check_clean(L, ivs, (0, 1, 2, 3))
    assert all(t1 < 290.0 for _, t1 in ivs)
    total = sum(t1 - t0 for t0, t1 in ivs)
    # 31 sentence gaps of 1 s and 3 inter-block gaps of ~3.75 s, minus 0.2 s
    # trims: ~29 s is all the plain gaps hold (the plan's 60 s needs pre-roll
    # and source-tightened sentence bounds, see below)
    assert total > 28.0
    # inter-block gaps are included (chirp cut out): one interval inside
    # each chirp-to-chirp gap between train blocks
    for b in (0, 1, 2):
        c_end = L.block_chirps(b)[1] + CHIRP
        c_next = L.block_chirps(b + 1)[0]
        assert any(c_end <= t0 and t1 <= c_next for t0, t1 in ivs)
    print(f"train gaps: {len(ivs)} intervals, {total:.1f} s")


@need_data
def test_gap_intervals_real_layout_test_side():
    L = load_layout(SRC_JSON)
    ivs = gap_intervals(L, "test")
    _check_clean(L, ivs, (4, 5, 6, 7))
    assert all(t0 > 290.0 for t0, _ in ivs)
    print(f"test gaps: {len(ivs)} intervals, {sum(b - a for a, b in ivs):.1f} s")


@pytest.mark.skipif(not os.path.exists(SRC_WAV), reason="data/ absent")
def test_gap_intervals_tightened_by_source_speech():
    import soundfile as sf

    L = load_layout(SRC_JSON)
    src, fs = sf.read(SRC_WAV)
    assert fs == L.fs
    plain = sum(b - a for a, b in gap_intervals(L, "train"))
    ivs = gap_intervals(L, "train", source=src)
    tight = sum(b - a for a, b in ivs)
    assert tight > plain + 10.0
    # no source speech (within 40 dB of the peak frame) inside any interval
    # once the trim is put back
    h = int(0.01 * fs)
    n = len(src) // h
    e = 10 * np.log10(np.mean(src[: n * h].reshape(n, h) ** 2, 1) + 1e-20)
    thr = e.max() - 40.0
    for t0, t1 in ivs:
        # one frame of slack for the frame grid
        a, b = int(np.ceil((t0 - 0.2) / 0.01)) + 1, int(np.floor((t1 + 0.2) / 0.01)) - 1
        assert e[a:b].max() <= thr, (t0, t1)
    print(f"train gaps tightened by source: {tight:.1f} s (plain {plain:.1f} s)")


# ---------------------------------------------------------------- synthetic
def _toy_layout():
    # 2 blocks, chirps at 1, 11 | 14, 24; sentences 2-5, 6-9 | 15-18, 19-23
    sents = (
        Sentence(0, 0, 2.0, 5.0, "a", ""),
        Sentence(1, 0, 6.0, 9.0, "b", ""),
        Sentence(2, 1, 15.0, 18.0, "c", ""),
        Sentence(3, 1, 19.0, 23.0, "d", ""),
    )
    return SourceLayout(48000, 26.0, sents, (1.0, 11.0, 14.0, 24.0))


def test_gap_intervals_toy_layout():
    L = _toy_layout()
    ivs = gap_intervals(L, "train", trim_s=0.2)  # both toy blocks <= 3: train
    exp = [
        (1.45, 1.8), (5.2, 5.8), (9.2, 10.8),   # block 0
        (11.45, 13.8),                           # inter-block, chirps cut out
        (14.45, 14.8), (18.2, 18.8), (23.2, 23.8),
    ]
    assert np.allclose(ivs, exp)


def _toy_take(L, fs_take, off, drift_ppm, f0=440.0, dur=30.0):
    """A take whose sample at take time t is sin(2 pi f0 tau(t)), tau = source time."""
    r = 1 + drift_ppm * 1e-6
    t = np.arange(int(dur * fs_take)) / fs_take
    tau = (t - off) / r
    take = np.sin(2 * np.pi * f0 * tau)
    aligns = []
    for b in (0, 1):
        c1, c2 = L.block_chirps(b)
        aligns.append(BlockAlign(b, 2, off + c1 * r, off + c2 * r, drift_ppm, 30.0))
    return take, aligns


def test_extract_noise_length_and_mapping():
    L = _toy_layout()
    fs_take, fs_out, off, d = 96000, 16000, 1.234, 170.0
    take, aligns = _toy_take(L, fs_take, off, d)
    ivs = gap_intervals(L, "train")
    xf = 0.01
    out = extract_noise(take, fs_take, aligns, L, ch=2, fs_out=fs_out, xfade_s=xf)
    n = [int(round((b - a) * fs_out)) for a, b in ivs]
    nx = int(round(xf * fs_out))
    assert len(out) == sum(n) - nx * (len(n) - 1)
    # away from the crossfades every segment is the source-time sinusoid
    pos = 0
    for (t0, _), ni in zip(ivs, n):
        k = np.arange(nx, ni - nx)
        want = np.sin(2 * np.pi * 440.0 * (t0 + k / fs_out))
        got = out[pos + k]
        assert np.max(np.abs(got - want)) < 1e-2
        pos += ni - nx


def test_extract_noise_picks_the_channel_and_rejects_foreign_aligns():
    L = _toy_layout()
    take, aligns = _toy_take(L, 96000, 0.5, 170.0)
    multi = np.stack([np.zeros_like(take), np.zeros_like(take), take, np.zeros_like(take)])
    a = extract_noise(take, 96000, aligns, L, ch=2)
    b = extract_noise(multi, 96000, aligns, L, ch=2)
    assert np.allclose(a, b)
    with pytest.raises(ValueError):
        extract_noise(take, 96000, aligns, L, ch=0)  # aligns are for ch 2 only


def test_preroll_interval_and_gate(rng):
    L = _toy_layout()
    iv = preroll_interval(4.0, L, head_s=0.5, trim_s=0.2)
    assert np.allclose(iv, (0.5, 4.0 + 1.0 - 0.2))
    assert preroll_interval(-0.5, L) is None  # take began after the first chirp

    fs = 96000
    noise = rng.standard_normal(10 * fs)
    from uwse.audio import resample

    gap = resample(rng.standard_normal(5 * fs), fs, 16000)  # same noise, at 16 kHz
    pr = extract_preroll(noise, fs, 4.0, L, gap)
    assert pr is not None and len(pr) == int(round((iv[1] - iv[0]) * 16000))
    # thrusters not yet running: pre-roll 10 dB quieter -> rejected
    assert extract_preroll(noise * 10 ** (-10 / 20), fs, 4.0, L, gap) is None


def test_band_level_db_white_noise(rng):
    x = rng.standard_normal(16000 * 4)
    # 300-8000 Hz of 0-8000 Hz white noise keeps ~96% of the power
    assert abs(band_level_db(x, 16000) - 10 * np.log10(7700 / 8000)) < 0.3
