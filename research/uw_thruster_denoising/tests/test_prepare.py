"""Helpers of scripts/prepare.py (plan Task 2.5). Synthetic, no data needed."""

from __future__ import annotations

import importlib.util
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("prepare", os.path.join(_HERE, "..", "scripts", "prepare.py"))
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)

FS = 16000


def _speechlike(rng, n):
    """Band-limited noise with a slow on/off envelope (syllable-like)."""
    x = rng.standard_normal(n)
    env = (np.sin(2 * np.pi * 3.0 * np.arange(n) / FS) > 0).astype(float)
    return x * env


def test_band_lag_sign_and_value(rng):
    ref = _speechlike(rng, 3 * FS)
    lag = 37  # y is ref delayed by 37 samples
    y = np.concatenate([np.zeros(lag), ref[:-lag]])
    y = y + 0.5 * rng.standard_normal(len(y)) * np.std(ref)  # 6 dB SNR
    got = prepare.band_lag(y, ref, FS)
    assert got["lag_samples"] == lag
    # the evaluator's convention: ref shifted by +lag lines up with y
    shifted = np.concatenate([np.zeros(got["lag_samples"]), ref[: len(ref) - got["lag_samples"]]])
    assert np.corrcoef(shifted, y)[0, 1] > 0.8


def test_band_lag_respects_window(rng):
    ref = _speechlike(rng, 2 * FS)
    y = np.concatenate([np.zeros(800), ref[:-800]])  # 50 ms, outside +-20 ms
    got = prepare.band_lag(y, ref, FS, max_lag_s=0.02)
    assert abs(got["lag_samples"]) <= int(0.02 * FS)


def test_active_snr_db_recovers_known_snr(rng):
    n = 4 * FS
    clean = _speechlike(rng, n) * 0.01
    noise_gap = rng.standard_normal(10 * FS) * 0.02  # separate noise-only recording
    noise_in_cut = rng.standard_normal(n) * 0.02
    noisy = clean + noise_in_cut
    act = prepare.active_mask(clean, FS)
    # truth: speech power over active frames vs noise power
    ps = np.mean(clean[act] ** 2)
    pn = np.mean(noise_gap**2)
    truth = 10 * np.log10(ps / pn)
    got = prepare.active_snr_db([noisy], [clean], noise_gap, FS, lo=None, hi=None)
    assert abs(got - truth) < 0.5


def test_xfade_concat_length():
    a, b = np.ones(1000), np.ones(500)
    out = prepare.xfade_concat([a, b], 160)
    assert len(out) == 1000 + 500 - 160
