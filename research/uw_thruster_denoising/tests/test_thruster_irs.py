import numpy as np
from scipy.signal import fftconvolve

from uwse.thruster.irs import estimate_ir, estimate_ir_multi, fit_error_db

FS = 16000


def _known_ir(rng, delay_s=0.02, tail_s=0.3):
    d = int(round(delay_s * FS))
    n = int(round(tail_s * FS))
    t = np.arange(n) / FS
    tail = 0.3 * rng.standard_normal(n) * np.exp(-t / 0.05)
    h = np.zeros(d + n)
    h[d:] = tail
    h[d] = 1.0  # direct path dominates
    return h, d


def _observe(rng, x, h, noise_db=-40.0):
    # full convolution: the recording window holds the whole response, as a
    # sentence cut (speech followed by silence padding) does
    y = fftconvolve(x, h)
    noise = rng.standard_normal(len(y))
    noise *= np.sqrt(np.mean(y**2) / np.mean(noise**2)) * 10 ** (noise_db / 20)
    return y + noise


def test_estimate_ir_recovers_known_ir(rng):
    x = rng.standard_normal(5 * FS)
    h, d = _known_ir(rng)
    y = _observe(rng, x, h)
    n_taps, pre_s = int(0.5 * FS), 0.01
    est = estimate_ir(x, y, FS, n_taps, pre_s=pre_s)
    assert est.shape == (n_taps,)
    npre = int(round(pre_s * FS))
    assert int(np.argmax(np.abs(est))) == npre + d
    assert fit_error_db(x, y, est, FS, pre_s=pre_s) < -30
    # the taps match the true IR (index npre is lag 0)
    true = np.zeros(n_taps)
    true[npre : npre + len(h)] = h
    assert 10 * np.log10(np.sum((est - true) ** 2) / np.sum(true**2)) < -25


def test_estimate_ir_negative_lag_is_kept_in_pre_taps(rng):
    # y leads x by 5 ms: lag -80 samples must land at index npre - 80
    x = rng.standard_normal(2 * FS)
    y = np.roll(x, -80)
    y[-80:] = 0
    est = estimate_ir(x, y, FS, 4000, pre_s=0.01)
    assert int(np.argmax(np.abs(est))) == 160 - 80


def test_fit_error_db_zero_ir_is_zero_db(rng):
    x = rng.standard_normal(FS)
    y = rng.standard_normal(FS)
    assert abs(fit_error_db(x, y, np.zeros(100), FS)) < 1e-9


def test_estimate_ir_multi_averages_pairs(rng):
    h, d = _known_ir(rng)
    pairs = []
    for n in (2 * FS, 3 * FS, int(1.5 * FS)):
        x = rng.standard_normal(n)
        pairs.append((x, _observe(rng, x, h)))
    n_taps, pre_s = int(0.5 * FS), 0.01
    est = estimate_ir_multi(pairs, FS, n_taps, pre_s=pre_s)
    assert est.shape == (n_taps,)
    assert int(np.argmax(np.abs(est))) == int(round(pre_s * FS)) + d
    for x, y in pairs:
        assert fit_error_db(x, y, est, FS, pre_s=pre_s) < -30
