"""Cross-module integration checks added by the integrator.

- kiel_unet LoRA mode inserts its own LoRA factors; a LoRA checkpoint cannot be
  silently half-loaded into a plain model (§7.2).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def test_kiel_lora_mode_inserts_factors(tmp_path):
    pytest.importorskip("peft")
    from uwse.adapters import build

    se = build("kiel_unet")
    se.load_pretrained()
    n_full = sum(p.numel() for p in se.trainable_params("full"))
    ps = se.trainable_params("lora")
    n_lora = sum(p.numel() for p in ps)
    assert 0 < n_lora < 0.2 * n_full
    assert all(p.requires_grad for p in ps)
    # calling again must not wrap twice
    assert sum(p.numel() for p in se.trainable_params("lora")) == n_lora
    path = tmp_path / "lora.pt"
    se.save_checkpoint(str(path))
    fresh = build("kiel_unet")
    fresh.load_pretrained()
    with pytest.raises(RuntimeError):
        fresh.load_checkpoint(str(path))  # strict Kiel load: key mismatch is an error
    fresh.trainable_params("lora")
    fresh.load_checkpoint(str(path))


def test_base_load_checkpoint_rejects_lora_keys(tmp_path):
    from uwse.adapters.base import SEAdapter

    class Tiny(SEAdapter):
        name = "tiny"
        sample_rate = 16000

        def load_pretrained(self):
            self.model = torch.nn.Sequential(torch.nn.Linear(4, 4))

        def enhance(self, wav):
            return wav

        def loss(self, noisy, clean):
            return torch.zeros(())

    a = Tiny("cpu")
    a.load_pretrained()
    sd = {"0.base_layer.weight": torch.zeros(4, 4), "0.lora_A.default.weight": torch.zeros(2, 4)}
    torch.save({"model": sd}, tmp_path / "x.pt")
    with pytest.raises(RuntimeError, match="LoRA"):
        a.load_checkpoint(str(tmp_path / "x.pt"))
