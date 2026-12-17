"""scripts/evaluate.py on a tiny fake data/prepared (plan Task 3.2, Step 1).

Torch-free: a stub ASR returns the reference text, a stub scorer stands in for
NonIntrusive, and the normalizer is plain lower-casing (no whisper import).
Needs jiwer, pesq and pystoi, so in practice it runs on lambda1.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("jiwer")
pytest.importorskip("pesq")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("evaluate", os.path.join(_HERE, "..", "scripts", "evaluate.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

FS = 16000
TEXT = {35: "THE CAT SAT ON THE MAT", 36: "A DOG RAN HOME"}


class StubASR:
    name = "stub-asr"

    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def transcribe(self, audio):
        self.calls += 1
        return {"text": self.texts.pop(0)}

    def info(self):
        return {"backend": "stub"}


class NoASR(StubASR):
    def transcribe(self, audio):
        raise AssertionError("transcript should have come from the cache")


def stub_scorer(x):
    return {k: float(np.std(x)) for k in ev.NONINTRUSIVE_KEYS}


def _speechlike(rng, n):
    x = rng.standard_normal(n)
    env = (np.sin(2 * np.pi * 3.0 * np.arange(n) / FS) > 0).astype(float)
    return 0.1 * x * env


def _row(take, level, idx, path, lag=0, psr=None, played=True, side="test"):
    return {"take": take, "level": level, "ch": 0, "idx": idx, "block": idx // 10, "side": side,
            "item_id": f"u{idx}", "text": TEXT.get(idx, "X"), "path": path, "played": played,
            "lag_samples": lag, "lag_psr_db": psr}


@pytest.fixture
def prepared(tmp_path, rng):
    root = tmp_path / "prepared"
    rows = []
    for idx, lag, psr in [(35, 5, 12.0), (36, 999, 1.0)]:  # idx 36: unreliable lag -> median (5)
        clean = _speechlike(rng, 2 * FS)
        noisy = np.concatenate([np.zeros(5), clean[:-5]]) + 0.01 * rng.standard_normal(2 * FS)
        for take, level, x, lg, ps in [("clean_nothruster", "clean", clean, 0, None),
                                       ("L1_pwm1367", "L1", noisy, lag, psr)]:
            p = f"cuts/{take}/ch0/{idx:02d}.wav"
            os.makedirs(root / os.path.dirname(p), exist_ok=True)
            sf.write(root / p, x, FS, subtype="FLOAT")
            rows.append(_row(take, level, idx, p, lg, ps))
    # rows that must never be scored on the test side
    rows.append(_row("L1_pwm1367", "L1", 58, "cuts/L1_pwm1367/ch0/58.wav", played=False))
    rows.append(_row("L1_pwm1367", "L1", 3, "cuts/L1_pwm1367/ch0/03.wav", side="train"))
    with open(root / "cuts" / "index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return root


def _read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def test_select_items(prepared):
    rows = ev.load_index(str(prepared))
    test = ev.select_items(rows, "S0", "test", ["L1"])
    assert [(r["take"], r["idx"]) for r in test] == [("L1_pwm1367", 35), ("L1_pwm1367", 36)]
    assert [r["idx"] for r in ev.select_items(rows, "clean", "test", ["L1"])] == [35, 36]
    assert [r["idx"] for r in ev.select_items(rows, "S0", "dev", ["L1"])] == [3]


def test_effective_lag_median_fallback(prepared):
    rows = ev.load_index(str(prepared))
    lags = ev.effective_lags(rows)
    assert lags[("L1_pwm1367", 0, 35)] == (5, False)
    assert lags[("L1_pwm1367", 0, 36)] == (5, True)
    assert lags[("clean_nothruster", 0, 35)] == (0, False)


def test_shift_ref():
    c = np.arange(1, 6, dtype=float)
    assert np.array_equal(ev.shift_ref(c, 2, 5), [0, 0, 1, 2, 3])
    assert np.array_equal(ev.shift_ref(c, -1, 6), [2, 3, 4, 5, 0, 0])


def test_s0_writes_expected_rows_and_caches(prepared, tmp_path):
    out = tmp_path / "eval"
    asr = StubASR([TEXT[35], TEXT[36]])
    rows = ev.evaluate(str(prepared), "S0", "test", ["L1"], str(out), asr=asr, scorer=stub_scorer,
                       normalizer=str.lower)
    assert asr.calls == 2
    got = _read(out / "S0" / "test" / "metrics.jsonl")
    assert len(got) == len(rows) == 2
    need = {"system", "side", "take", "level", "ch", "idx", "block", "ref", "hyp", "errors", "n_ref",
            "pesq_wb", "estoi", "si_sdr", *ev.NONINTRUSIVE_KEYS}
    for r in got:
        assert need <= set(r)
        assert r["errors"] == 0 and r["n_ref"] == len(TEXT[r["idx"]].split())
        assert r["si_sdr"] > 10  # 5-sample lag compensated, noise ~17 dB down
        assert r["system"] == "S0" and r["side"] == "test" and r["level"] == "L1"
    assert got[1]["lag_fallback"] is True and got[1]["lag_used"] == 5
    # second run: transcripts come from the cache
    ev.evaluate(str(prepared), "S0", "test", ["L1"], str(out), asr=NoASR([]), scorer=stub_scorer,
                normalizer=str.lower)


def test_clean_and_enhanced_cache(prepared, tmp_path):
    out = tmp_path / "eval"
    ev.evaluate(str(prepared), "clean", "test", ["L1"], str(out), asr=StubASR([TEXT[35], "A DOG"]),
                scorer=stub_scorer, normalizer=str.lower)
    got = _read(out / "clean" / "test" / "metrics.jsonl")
    assert [r["level"] for r in got] == ["clean", "clean"]
    assert all(math.isnan(r["si_sdr"]) for r in got)  # no intrusive scores for the clean take
    assert got[1]["errors"] == 2
    calls = []

    def halve(x):
        calls.append(1)
        return 0.5 * x

    for _ in range(2):
        ev.evaluate(str(prepared), "S1", "test", ["L1"], str(out), asr=StubASR([TEXT[35], TEXT[36]]),
                    scorer=stub_scorer, normalizer=str.lower, enhancer=halve)
    assert len(calls) == 2  # second pass read runs/eval/S1/<take>/ch0/<idx>.wav
    assert (out / "S1" / "L1_pwm1367" / "ch0" / "35.wav").exists()
    s1 = _read(out / "S1" / "test" / "metrics.jsonl")
    assert s1[0]["si_sdr"] > 10  # scale-invariant


def test_s3_has_wer_only(prepared, tmp_path):
    out = tmp_path / "eval"
    ev.evaluate(str(prepared), "S3", "test", ["L1"], str(out), asr=StubASR([TEXT[35], TEXT[36]]),
                scorer=stub_scorer, normalizer=str.lower)
    got = _read(out / "S3" / "test" / "metrics.jsonl")
    assert "si_sdr" not in got[0] and "dnsmos_ovrl" not in got[0]
    assert got[0]["errors"] == 0


def test_summarize_corpus_wer(prepared, tmp_path):
    out = tmp_path / "eval"
    ev.evaluate(str(prepared), "S0", "test", ["L1"], str(out), asr=StubASR([TEXT[35], "A DOG"]),
                scorer=stub_scorer, normalizer=str.lower)
    spec = importlib.util.spec_from_file_location("summarize_eval",
                                                  os.path.join(_HERE, "..", "scripts", "summarize_eval.py"))
    se = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(se)
    s = se.summarize(se.load_rows(str(out), "test"))
    assert len(s) == 1 and s[0]["n"] == 2
    assert abs(s[0]["wer"] - 100 * 2 / 10) < 1e-9  # 2 deletions over 6 + 4 reference words
    assert "| S0 | L1 | 2 | 20.0 |" in se.format_table(s)
