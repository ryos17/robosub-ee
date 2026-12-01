"""WhisperASR device handling: the MPS load path and the fp16 default (no model download)."""

import pytest

torch = pytest.importorskip("torch")
whisper = pytest.importorskip("whisper")

from uwse.evaluation import asr as A  # noqa: E402


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)
        heads = torch.zeros(4, 6, dtype=torch.bool)
        heads[2:, 3:] = True
        self.register_buffer("alignment_heads", heads.to_sparse(), persistent=False)


def test_load_whisper_mps_densifies_alignment_heads(monkeypatch):
    calls = {}

    def fake_load(name, device=None, download_root=None):
        calls.update(name=name, device=device, root=download_root)
        return _Tiny()

    monkeypatch.setattr(whisper, "load_model", fake_load)
    m = A._load_whisper_mps("large-v3", device="cpu", download_root="x")  # "cpu" stands in for "mps" here
    assert calls == {"name": "large-v3", "device": "cpu", "root": "x"}  # always built on the CPU first
    assert not m.alignment_heads.is_sparse and int(m.alignment_heads.sum()) == 6
    assert "alignment_heads" not in m.state_dict()  # still a non-persistent buffer


def test_fp16_only_on_cuda():
    assert A.WhisperASR(device="cuda").fp16
    assert not A.WhisperASR(device="mps").fp16
    assert not A.WhisperASR(device="cpu").fp16


def test_mps_device_routes_to_mps_loader(monkeypatch):
    seen = []
    monkeypatch.setattr(A, "_load_whisper_mps", lambda n, d, r=None: seen.append((n, d)) or _Tiny())
    monkeypatch.setattr(A, "_load_whisper_on_device", lambda *a, **k: pytest.fail("CUDA loader used for mps"))
    asr = A.WhisperASR("large-v3", device="mps")
    assert isinstance(asr.model, _Tiny) and seen == [("large-v3", "mps")]
