"""Tests for uwse.uwsim.noise, the part of the pool simulator kept for the thruster study.

Carried over from the deleted tests/test_uwsim_chain.py (noise section), plus a check that
the filter helpers moved here from the deleted uwsim.chain still match scipy.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from uwse.uwsim.noise import (NoiseBank, _butter, band_snr_db, bubble_noise, energy_vad,
                              minnaert_frequency, mix_at_snr, sosfiltfilt_ftz)

FS = 48000


def speechlike(rng, dur=1.0, fs=FS):
    """Band-limited noise gated on/off like speech (for VAD/SNR tests)."""
    sos = butter(4, (200, 6000), "band", fs=fs, output="sos")
    x = sosfiltfilt(sos, rng.standard_normal(int(dur * fs)))
    env = np.repeat(rng.random(int(np.ceil(dur * 10))) > 0.3, fs // 10)[: x.size]
    return x * env


def test_sosfiltfilt_ftz_matches_scipy(rng):
    x = rng.standard_normal(20000)
    x[5000:9000] = 0.0  # a run of exact zeros (the dither path)
    sos, zi = _butter(4, (500.0, 8000.0), "band", float(FS))
    np.testing.assert_allclose(sosfiltfilt_ftz(sos, x, zi), sosfiltfilt(sos, x), rtol=0, atol=1e-12)
    np.testing.assert_allclose(sosfiltfilt_ftz(sos, x[:12000] + 1.0), sosfiltfilt(sos, x[:12000] + 1.0),
                               rtol=0, atol=1e-12)


def test_minnaert_frequency_surface():
    assert minnaert_frequency(1e-3) == pytest.approx(3.29e3, rel=0.01)


@pytest.mark.parametrize("snr", [-10.0, 0.0, 12.5, 25.0])
def test_mix_at_snr_hits_target(rng, snr):
    s = speechlike(rng)
    n = rng.standard_normal(30000)  # shorter than speech -> tiled
    mix, ns = mix_at_snr(s, n, snr, FS, band=(500, 8000))
    assert mix.shape == s.shape
    assert abs(band_snr_db(s, ns, FS, (500, 8000)) - snr) < 0.2
    mask = energy_vad(s, FS)
    _, ns2 = mix_at_snr(s, n, snr, FS, band=(500, 8000), active_mask=mask)
    assert abs(band_snr_db(s, ns2, FS, (500, 8000), mask) - snr) < 0.2


def test_bubble_noise(rng):
    assert not np.any(bubble_noise(FS, 1.0, 0.0, rng=rng))
    b = bubble_noise(FS, 2.0, 20.0, (0.5e-3, 3e-3), rng)
    assert np.isfinite(b).all() and abs(np.sqrt(np.mean(b ** 2)) - 1) < 1e-6
    f = np.fft.rfftfreq(b.size, 1 / FS)
    pk = f[np.argmax(np.abs(np.fft.rfft(b)))]
    assert 900 < pk < 7500  # Minnaert 1.1-6.6 kHz


@pytest.fixture
def noise_dir(tmp_path, rng):
    for sub, name in (("thruster", "unitA_t50.wav"), ("thruster", "unitB_t50.wav"), ("ambient", "pumps_on.wav")):
        os.makedirs(tmp_path / sub, exist_ok=True)
        sf.write(tmp_path / sub / name, 0.1 * rng.standard_normal(16000), 16000)
    return str(tmp_path)


def test_noise_bank_splits_and_determinism(noise_dir):
    bank = NoiseBank(noise_dir, fs=FS)
    assert len(bank) == 3
    assert [it.path for it in bank.select("thruster", "test")] == ["thruster/unitB_t50.wav"]
    assert [it.path for it in bank.select("thruster", "train")] == ["thruster/unitA_t50.wav"]
    a, ia = bank.draw(30000, np.random.default_rng(5), "thruster", "train")
    b, ib = bank.draw(30000, np.random.default_rng(5), "thruster", "train")
    assert a.shape == (30000,) and np.array_equal(a, b) and ia == ib
    big, _ = bank.draw(200000, np.random.default_rng(1), "ambient", None)  # longer than file: looped
    assert big.shape == (200000,)
