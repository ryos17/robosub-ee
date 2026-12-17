"""ThrusterPairs: LibriSpeech * measured pool IR + thruster noise (plan Task 4.1)."""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from uwse.thruster.pairs import ThrusterPairs  # noqa: E402
from uwse.uwsim.noise import band_snr_db  # noqa: E402

FS = 16000
LAG0 = 160


def _speechlike(rng, n):
    t = np.arange(n) / FS
    env = np.clip(np.sin(2 * np.pi * 3.0 * t), 0, None) ** 2
    return 0.1 * env * rng.standard_normal(n)  # broadband, so cross-correlation lags are unique


def _ir(rng, delay=LAG0, n=4000):
    h = np.zeros(n)
    h[delay] = 1.0
    tail = rng.standard_normal(n - delay - 1) * np.exp(-np.arange(n - delay - 1) / 800) * 0.1
    h[delay + 1:] = tail
    return h


@pytest.fixture
def ds_factory(rng):
    clean = [_speechlike(rng, int(FS * d)) for d in (6.0, 2.5, 9.0)]
    irs = [_ir(rng), _ir(rng)]
    noises = [rng.standard_normal(FS * 20), rng.standard_normal(FS * 15) * 0.3]

    def make(**kw):
        kw.setdefault("n_items", 50)
        return ThrusterPairs(clean, irs, noises, FS, **kw)

    return make


def test_deterministic_per_index(ds_factory):
    a, b = ds_factory(seed=3), ds_factory(seed=3)
    for i in (0, 7):
        x1, y1, m1 = a[i]
        x2, y2, m2 = b[(i, 12345)]  # crop seed of the step sampler is ignored
        assert torch.equal(x1, x2) and torch.equal(y1, y2)
        assert m1["snr_db"] == m2["snr_db"]
    x0, _, _ = a[0]
    x1, _, _ = a[1]
    assert not torch.equal(x0, x1)
    assert not torch.equal(ds_factory(seed=4)[0][0], x0)


def test_segment_length_and_peak(ds_factory):
    ds = ds_factory(segment_s=4.0)
    for i in range(10):
        x, y, m = ds[i]
        assert x.shape == y.shape == (4 * FS,)
        assert x.dtype == torch.float32
        assert float(x.abs().max()) <= 0.99 + 1e-6
        assert {"path", "utt_id", "snr_db", "ir", "noise"} <= set(m)


def test_noise_is_the_difference_and_snr_matches(ds_factory):
    ds = ds_factory(segment_s=4.0)
    for i in range(8):
        x, y, m = ds[i]
        comp = ds.components(i)
        diff = (x - y).double().numpy()
        np.testing.assert_allclose(diff, comp["noise"] * comp["gain"], atol=1e-6)
        snr = band_snr_db(y.double().numpy(), diff, FS, band=(300.0, 8000.0))
        assert abs(snr - m["snr_db"]) < 0.5, (snr, m["snr_db"])
        assert -15.0 <= m["snr_db"] <= 5.0


def test_whole_utterance_and_target_alignment(ds_factory, rng):
    ds = ds_factory(segment_s=None, ir_stretch=0.0)
    lens = set()
    for i in range(12):
        x, y, m = ds[i]
        comp = ds.components(i)
        assert x.shape == y.shape == (comp["clean"].size,)
        lens.add(x.shape[0])
        # target = clean * h with the direct path delayed by the guard only (64 samples):
        # the reverberant target and the speech in `noisy` are the same signal
        s = comp["clean"]
        g = m["align_guard"]
        c = np.correlate(y.double().numpy()[: 2 * FS], np.concatenate([np.zeros(g), s])[: 2 * FS], "full")
        lag = int(np.argmax(np.abs(c))) - (2 * FS - 1)
        assert lag == 0
        assert g == 64
    assert lens == {int(FS * d) for d in (6.0, 2.5, 9.0)}


def test_max_len_filter_and_level(ds_factory):
    ds = ds_factory(segment_s=None, max_s=7.0)
    for i in range(10):
        x, _, m = ds[i]
        assert x.shape[0] <= 7 * FS
        rms_db = 20 * np.log10(float(x.double().pow(2).mean().sqrt()))
        assert rms_db <= -15.0 + 1e-6 and (rms_db >= -35.0 - 1e-6 or m["peak_limited"])


PREP = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "prepared")


@pytest.mark.skipif(not os.path.isdir(os.path.join(PREP, "irs")), reason="needs data/prepared")
def test_from_prepared(rng):
    clean = [_speechlike(rng, FS * 5)]
    ds = ThrusterPairs.from_prepared(PREP, clean, n_items=10)
    assert len(ds.irs) == 4 and len(ds.noises) == 8
    x, y, m = ds[0]
    assert x.shape == (4 * FS,) and m["noise"].startswith(("L1_", "L2_"))
