"""URGENT 2025 TF-GridNet baseline (zero-shot only).

Implements the "universal" C1 row of RESEARCH_PLAN.md §7.1/§7.3:
``kohei0209/tfgridnet_urgent25`` (8.5M parameters, CC BY 4.0, arXiv 2505.23212),
loaded with ESPnet's ``SeparateSpeech.from_pretrained``. ESPnet is a heavy,
optional dependency and is not part of the ``uwse`` env, so it is imported
lazily and a clear ImportError is raised when it is missing. The model is
sampling-frequency independent; we feed it 16 kHz (the plan's scoring rate).

Fine-tuning (thruster study S2, plan Task 4.2): ``forward_train`` runs
``enh_model.encoder -> separator -> decoder`` with gradients, replicating
``SeparateSpeech.__call__`` for this model (sfi processing at ``fs``, per-item
variance normalisation of the input and the inverse scaling of the output, no
segmenting, no category). It returns the output at the input's scale, i.e. what
``enhance`` returns before its peak normalisation to 0.9. ``loss`` is
``-SI-SDR + 0.5 * multi-resolution STFT magnitude L1`` (see `multires_mag_l1`).
Checkpoints are the `SEAdapter` default (``enh_model.state_dict()``).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .base import SEAdapter, register
from .identity import as_batch, chunked_apply, fit_length, pretrained_dir, si_snr

_INSTALL_HINT = (
    "tfgridnet_urgent25 needs ESPnet: `pip install espnet espnet_model_zoo` "
    "(ESPnet pins its own torch range; prefer a separate env)."
)


def multires_mag_l1(est: Tensor, ref: Tensor, fft_sizes=(256, 512, 768, 1024)) -> Tensor:
    """Mean over resolutions of the mean |(|EST| - |REF|)|, both scaled by 1/std(ref).

    Hann window, hop n_fft / 2 (the resolutions of the model's native
    ``MultiResL1SpecLoss``). Scaling by the reference's standard deviation makes the
    term independent of the item level, so it stays comparable to SI-SDR in dB.
    """
    est, ref = est.float(), ref.float()
    scale = ref.std(dim=-1, keepdim=True).clamp_min(1e-8)
    est, ref = est / scale, ref / scale
    total = est.new_zeros(())
    for n in fft_sizes:
        win = torch.hann_window(n, device=est.device)
        E = torch.stft(est, n, n // 2, window=win, return_complex=True).abs()
        R = torch.stft(ref, n, n // 2, window=win, return_complex=True).abs()
        total = total + (E - R).abs().mean()
    return total / len(fft_sizes)


def _patch_bf16_complex(separator: torch.nn.Module) -> None:
    """Let the separator run under bf16 autocast.

    TFGridNetV3 builds its complex output with ``torch.complex``, which rejects
    bfloat16; cast the real/imag parts to float32 first (a no-op outside autocast).
    """
    import sys

    mod = sys.modules.get(type(separator).__module__)
    f = getattr(mod, "new_complex_like", None)
    if f is None or getattr(f, "_uwse_bf16", False):
        return

    def new_complex_like(ref, real_imag):
        if isinstance(real_imag, tuple) and any(t.dtype == torch.bfloat16 for t in real_imag):
            real_imag = tuple(t.float() for t in real_imag)
        return f(ref, real_imag)

    new_complex_like._uwse_bf16 = True
    mod.new_complex_like = new_complex_like


@register("tfgridnet_urgent25")
class TFGridNetURGENTAdapter(SEAdapter):
    """Zero-shot TF-GridNet (URGENT 2025 challenge baseline)."""

    source = "kohei0209/tfgridnet_urgent25"
    sample_rate = 16000

    def __init__(
        self,
        device: str | torch.device = "cpu",
        chunk_seconds: float = 30.0,
        overlap_seconds: float = 1.0,
    ) -> None:
        super().__init__(device)
        self.separator = None
        self.chunk = int(chunk_seconds * self.sample_rate)
        self.overlap = int(overlap_seconds * self.sample_rate)

    def load_pretrained(self) -> None:
        try:
            from espnet2.bin.enh_inference import SeparateSpeech
        except ImportError as e:
            raise ImportError(_INSTALL_HINT) from e
        import os

        # keep the HF download under pretrained_models/ (no symlinks needed)
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        cache = str(pretrained_dir(self.name))
        try:
            self.separator = SeparateSpeech.from_pretrained(
                self.source, device=str(self.device), normalize_output_wav=True, cache_dir=cache
            )
        except TypeError:
            self.separator = SeparateSpeech.from_pretrained(
                self.source, device=str(self.device), normalize_output_wav=True
            )
        self.model = self.separator.enh_model
        self.model.eval()

    def to(self, device):
        super().to(device)
        if self.separator is not None:
            self.separator.device = str(self.device)
        return self

    def _run(self, wav: Tensor) -> Tensor:
        out = self.separator(wav.detach().cpu().numpy(), fs=self.sample_rate)  # list[(B, T)]
        y = torch.as_tensor(np.asarray(out[0]), dtype=torch.float32)
        return fit_length(y, wav.shape[-1])

    def enhance(self, wav: Tensor) -> Tensor:
        if self.separator is None:
            self.load_pretrained()
        wav, was_1d = as_batch(wav)
        with torch.no_grad():
            # normalize_output_wav peak-normalizes every call, so chunk gains differ
            y = chunked_apply(self._run, wav.float().cpu(), self.chunk, self.overlap, match_gain=True)
        y = y.to(wav.device)
        return y[0] if was_1d else y

    # -- training (S2) --------------------------------------------------------
    def forward_train(self, noisy: Tensor) -> Tensor:
        """Differentiable (B, T) -> (B, T) at the input scale (no peak normalisation)."""
        if self.separator is None:
            self.load_pretrained()
        m = self.model
        _patch_bf16_complex(m.separator)
        x, was_1d = as_batch(noisy)
        x = x.to(self.device, torch.float32)
        B, T = x.shape
        lengths = torch.full((B,), T, dtype=torch.long, device=x.device)
        fs = self.sample_rate if self.separator.sfi_processing else None
        std = torch.std(x, dim=1, keepdim=True)  # SeparateSpeech: normalize_variance_per_ch
        normalize = bool(getattr(m, "normalize_variance_per_ch", False)
                         or getattr(m, "normalize_variance", False))
        if normalize:
            x = x / std.clamp_min(1e-8)
        feats, f_lens = m.encoder(x, lengths, fs=fs)
        feats, _, _ = m.separator(feats, f_lens, {})
        y = m.decoder(feats[0], lengths, fs=fs)[0]
        if normalize:
            y = y * std.clamp_min(1e-8)
        y = fit_length(y, T)
        return y[0] if was_1d else y

    def loss(self, noisy: Tensor, clean: Tensor, stft_weight: float = 0.5) -> Tensor:
        est = self.forward_train(noisy)
        with torch.autocast(device_type=est.device.type, enabled=False):
            est, ref = est.float(), clean.to(est.device).float()
            return -si_snr(est, ref).mean() + stft_weight * multires_mag_l1(est, ref)

    def trainable_params(self, mode: str = "full"):
        if mode != "full":
            raise NotImplementedError(f"{self.name}: mode {mode!r} not supported (full only)")
        if self.separator is None:
            self.load_pretrained()
        return [p for p in self.model.parameters() if p.requires_grad]
