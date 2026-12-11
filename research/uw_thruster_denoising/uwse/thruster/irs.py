"""Pool impulse responses by regularized frequency-domain deconvolution.

``x`` is the clean source (the playback signal, already on the take's clock and
sample rate), ``y`` the hydrophone recording of it. The IR is returned as
``n_taps`` taps covering lags ``[-pre_s, n_taps/fs - pre_s)``: output index
``round(pre_s*fs)`` is lag 0, so small alignment errors that put the direct
path slightly before lag 0 are not wrapped away.

Torch-free (numpy/scipy only).
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.signal import fftconvolve

__all__ = ["estimate_ir", "estimate_ir_multi", "fit_error_db"]


def _nfft(n: int) -> int:
    return 1 << int(np.ceil(np.log2(max(n, 2))))


def _taps_from_spectrum(H: np.ndarray, nfft: int, n_taps: int, npre: int) -> np.ndarray:
    h = np.fft.irfft(H, nfft)
    if npre > 0:
        return np.concatenate([h[nfft - npre :], h[: n_taps - npre]])
    return h[:n_taps].copy()


def _check(n_taps: int, npre: int) -> None:
    if n_taps <= 0 or not 0 <= npre < n_taps:
        raise ValueError(f"need 0 <= round(pre_s*fs)={npre} < n_taps={n_taps}")


def estimate_ir_multi(
    pairs: Iterable[tuple[np.ndarray, np.ndarray]],
    fs: int,
    n_taps: int,
    reg: float = 1e-3,
    pre_s: float = 0.01,
) -> np.ndarray:
    """IR from many (x, y) pairs: ``H = sum conj(X_i) Y_i / (sum |X_i|^2 + reg * mean sum |X_i|^2)``.

    Each pair is zero-padded to a common FFT length >= len(x) + len(y) + n_taps,
    so neither positive nor negative lags wrap circularly.

    The model is ``y = x * h`` (full convolution). ``y`` should therefore extend
    past the last active sample of ``x`` by the IR length (e.g. a sentence cut
    with silence padding); a ``y`` truncated mid-response biases the estimate
    (about -27 dB fit on white noise with a 0.3 s IR cut off at len(x)).
    """
    pairs = [(np.asarray(x, float), np.asarray(y, float)) for x, y in pairs]
    if not pairs:
        raise ValueError("no pairs")
    npre = int(round(pre_s * fs))
    _check(n_taps, npre)
    nfft = _nfft(max(len(x) + len(y) for x, y in pairs) + n_taps)
    sxy = np.zeros(nfft // 2 + 1, complex)
    sxx = np.zeros(nfft // 2 + 1)
    for x, y in pairs:
        X = np.fft.rfft(x, nfft)
        Y = np.fft.rfft(y, nfft)
        sxy += np.conj(X) * Y
        sxx += np.abs(X) ** 2
    H = sxy / (sxx + reg * np.mean(sxx))
    return _taps_from_spectrum(H, nfft, n_taps, npre)


def estimate_ir(
    x: np.ndarray,
    y: np.ndarray,
    fs: int,
    n_taps: int,
    reg: float = 1e-3,
    pre_s: float = 0.01,
) -> np.ndarray:
    """IR of one (x, y) pair; see :func:`estimate_ir_multi`."""
    return estimate_ir_multi([(x, y)], fs, n_taps, reg=reg, pre_s=pre_s)


def fit_error_db(
    x: np.ndarray, y: np.ndarray, h: np.ndarray, fs: int, pre_s: float = 0.01
) -> float:
    """``10 log10(|y - x*h|^2 / |y|^2)`` over the overlap, with ``h`` in the
    :func:`estimate_ir` convention (index ``round(pre_s*fs)`` is lag 0)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    npre = int(round(pre_s * fs))
    yhat = fftconvolve(x, np.asarray(h, float))[npre:]
    n = min(len(y), len(yhat))
    e = np.sum((y[:n] - yhat[:n]) ** 2)
    p = np.sum(y[:n] ** 2)
    return float(10 * np.log10(max(e, 1e-300) / max(p, 1e-300)))
