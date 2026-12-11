"""Non-intrusive speech-quality metrics: DNSMOS (P.835 + P.808) and TorchAudio-SQUIM.

`NonIntrusive` scores one 16 kHz mono clip without its matching clean
reference, so it applies equally to the noisy input, the enhanced output and
the clean take.

Choices (documented here because they change the numbers):

- **Level.** Every input is first scaled to -26 dBFS RMS, then scaled down
  further if its peak would exceed 0.99. The hydrophone cuts are quiet and
  uncalibrated while TF-GridNet peak-normalizes its output, and DNSMOS's
  P.835 model reads the raw waveform level, so without this the score would
  depend on gain rather than quality. speechmos also rejects samples outside
  [-1, 1]. The same normalized clip feeds SQUIM.
- **Short clips (DNSMOS).** speechmos's DNSMOS needs 9.01 s. For shorter
  clips it tiles the audio by repeated self-concatenation
  (``audio = np.append(audio, audio)``) until it is at least 9.01 s long, then
  averages 9.01 s windows hopped by 1 s. All the sentence cuts here are
  shorter than 9 s, so every one is scored on a tiled copy. That is the
  speechmos behaviour and it is left as is.
- **SQUIM objective** (`torchaudio.pipelines.SQUIM_OBJECTIVE`) predicts STOI,
  wide-band PESQ and SI-SDR from the clip alone.
- **SQUIM subjective** (`SQUIM_SUBJECTIVE`) predicts MOS and needs a clean
  reference that need *not* match the content (a "non-matching reference").
  The default is one fixed LibriSpeech dev-clean utterance: the first file of
  ``dev-clean`` in sorted path order (``1272/128104/1272-128104-0000.flac``),
  read only. It is level-normalized the same way.
"""

from __future__ import annotations

import glob
import os

import numpy as np

__all__ = ["NonIntrusive", "default_nmr_path", "level_normalize", "FS"]

FS = 16000
TARGET_DBFS = -26.0
PEAK_MAX = 0.99
LIBRISPEECH_DEV_CLEAN = "/datasets/speech/LibriSpeech/dev-clean"


def level_normalize(x: np.ndarray, target_dbfs: float = TARGET_DBFS, peak_max: float = PEAK_MAX) -> np.ndarray:
    """Scale to ``target_dbfs`` RMS, then down so the peak is at most ``peak_max``."""
    x = np.asarray(x, np.float64)
    r = np.sqrt(np.mean(x**2)) if x.size else 0.0
    if r <= 0 or not np.isfinite(r):
        return x.astype(np.float32)
    y = x * (10 ** (target_dbfs / 20) / r)
    p = np.max(np.abs(y))
    if p > peak_max:
        y *= peak_max / p
    return y.astype(np.float32)


def default_nmr_path(root: str = LIBRISPEECH_DEV_CLEAN) -> str:
    """The first dev-clean FLAC in sorted order (read only)."""
    files = sorted(glob.glob(os.path.join(root, "*", "*", "*.flac")))
    if not files:
        raise FileNotFoundError(f"no FLAC files under {root}; pass nmr_ref explicitly")
    return files[0]


class NonIntrusive:
    """DNSMOS + SQUIM scores for one 16 kHz mono clip.

    ``nmr_ref`` is the clean non-matching reference for SQUIM subjective
    (16 kHz mono); None loads :func:`default_nmr_path`.
    """

    keys = ("dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl", "dnsmos_p808",
            "squim_stoi", "squim_pesq", "squim_sisdr", "squim_mos")

    def __init__(self, device: str = "cuda", nmr_ref: np.ndarray | None = None) -> None:
        import torch
        from torchaudio.pipelines import SQUIM_OBJECTIVE, SQUIM_SUBJECTIVE

        self.device = torch.device(device)
        self.obj = SQUIM_OBJECTIVE.get_model().to(self.device).eval()
        self.subj = SQUIM_SUBJECTIVE.get_model().to(self.device).eval()
        if nmr_ref is None:
            from uwse.audio import load, resample

            self.nmr_path = default_nmr_path()
            nmr_ref, fs = load(self.nmr_path)
            if nmr_ref.ndim == 2:
                nmr_ref = nmr_ref[0]
            if fs != FS:
                nmr_ref = resample(nmr_ref, fs, FS)
        else:
            self.nmr_path = None
        self.nmr = torch.as_tensor(level_normalize(nmr_ref), device=self.device)[None]

    def info(self) -> dict:
        return {"nmr_path": self.nmr_path, "target_dbfs": TARGET_DBFS, "peak_max": PEAK_MAX}

    def __call__(self, wav16k: np.ndarray) -> dict[str, float]:
        import torch
        from speechmos import dnsmos

        x = level_normalize(np.asarray(wav16k).reshape(-1))
        d = dnsmos.run(x, sr=FS)
        out = {
            "dnsmos_sig": float(d["sig_mos"]),
            "dnsmos_bak": float(d["bak_mos"]),
            "dnsmos_ovrl": float(d["ovrl_mos"]),
            "dnsmos_p808": float(d["p808_mos"]),
        }
        with torch.no_grad():
            t = torch.as_tensor(x, device=self.device)[None]
            stoi, pesq, sisdr = self.obj(t)
            mos = self.subj(t, self.nmr)
        out.update(squim_stoi=float(stoi[0]), squim_pesq=float(pesq[0]),
                   squim_sisdr=float(sisdr[0]), squim_mos=float(mos[0]))
        return out
