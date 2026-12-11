"""NonIntrusive (DNSMOS + SQUIM) on a real clean cut vs the same at -5 dB white noise.

Needs torch, torchaudio, speechmos and data/prepared, so it runs on lambda1.
"""

import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUT = os.path.join(ROOT, "data", "prepared", "cuts", "clean_nothruster", "ch0", "05.wav")

KEYS = {"dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl", "dnsmos_p808",
        "squim_stoi", "squim_pesq", "squim_sisdr", "squim_mos"}


@pytest.fixture(scope="module")
def scorer():
    pytest.importorskip("torchaudio")
    pytest.importorskip("speechmos")
    import torch

    from uwse.thruster.nonintrusive import NonIntrusive

    return NonIntrusive(device="cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def clean():
    if not os.path.exists(CUT):
        pytest.skip("data/prepared not built here")
    from uwse.audio import load

    x, fs = load(CUT)
    assert fs == 16000
    return x.astype(np.float64)


def test_keys_and_finite(scorer, clean):
    out = scorer(clean)
    assert set(out) == KEYS
    assert all(np.isfinite(v) for v in out.values())


def test_clean_beats_noisy(scorer, clean):
    rng = np.random.default_rng(0)
    n = rng.standard_normal(len(clean))
    n *= np.sqrt(np.mean(clean**2) / np.mean(n**2) * 10 ** (5 / 10))  # SNR -5 dB
    a, b = scorer(clean), scorer(clean + n)
    assert a["dnsmos_ovrl"] > b["dnsmos_ovrl"]
    assert a["squim_pesq"] > b["squim_pesq"]


def test_short_clip_and_level_invariance(scorer, clean):
    short = clean[:16000]  # 1 s, shorter than DNSMOS's 9.01 s window
    out = scorer(short)
    assert all(np.isfinite(v) for v in out.values())
    loud = scorer(clean * 8.0)  # peak above 1 is fine: inputs are level-normalized
    quiet = scorer(clean)
    assert abs(loud["dnsmos_ovrl"] - quiet["dnsmos_ovrl"]) < 1e-3
