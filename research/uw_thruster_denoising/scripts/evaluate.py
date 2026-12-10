"""Evaluate one system on the thruster recordings (plan Task 3.2).

    python scripts/evaluate.py --system {clean,S0,S1,S2,S3} --side {test,dev} \
        [--ckpt PATH] [--name NAME] [--levels L1,L2] [--out runs/eval] [--device cuda] [--limit N]

Systems
-------
- ``clean``: the clean take (no thruster) itself. WER ceiling plus the
  non-intrusive metrics. No intrusive metrics: the clean take is its own
  reference, and a second clean playback does not exist (design doc).
- ``S0``: the unprocessed noisy cut (levels L1/L2). It doubles as the "input"
  row for the audio metrics.
- ``S1``: zero-shot TF-GridNet (``tfgridnet_urgent25``) on the noisy cut.
- ``S2``: the same adapter with fine-tuned weights, ``adapter.load_checkpoint(--ckpt)``.
- ``S3``: the noisy cut into Whisper with merged LoRA weights
  (``WhisperASR(lora_ckpt=--ckpt)``, the format written by
  ``uwse.train.whisper_lora.WhisperLoRATrainable.save``). WER only.

Items
-----
Rows of ``data/prepared/cuts/index.jsonl`` with ``played: true``. ``--side
test`` is the test side, idx 35-57 (sentences 58+ were never played).
``--side dev`` is the train side, idx 0-34: the "real dev" set, used only for
checkpoint selection and sanity checks, never for reporting.

Intrusive metrics (S0, S1, S2)
------------------------------
The reference is the clean-take cut of the same channel and sentence, shifted
by the row's ``lag_samples`` as ``ref[n] = clean[n - lag]`` (zeros outside).
When ``lag_psr_db`` is missing or below 3 dB the lag is unreliable, and the
median ``lag_samples`` of the reliable rows of that take and channel is used
instead (``lag_fallback: true`` in the row). Scores are computed on the
sentence interval only: the 0.25 s pads at both ends of the cut are dropped
(``PAD_S``, data/README.md), after both signals are put on the noisy cut's
length. PESQ-WB uses ``uwse.evaluation.metrics.pesq_wb`` directly, without a
gain change: P.862 level-aligns both signals internally, and TF-GridNet's
output is peak-normalized anyway. SI-SDR is scale-invariant. ESTOI is
band-limited to 300-8000 Hz (``ESTOI_BAND``), the band used for the SNRs in
data preparation; the speaker radiates little below 300 Hz and the thruster
dominates there.

Non-intrusive metrics (clean, S0, S1, S2)
-----------------------------------------
``uwse.thruster.nonintrusive.NonIntrusive`` on the same sentence interval of
the scored audio (it level-normalizes internally).

WER
---
Whisper large-v3 (``WhisperASR``, ``DecodeConfig`` defaults: English,
beam 5, temperature 0) on the whole cut, pads included. Reference and
hypothesis go through Whisper's English normalizer; per-utterance counts come
from ``utterance_counts``, and corpus WER is summed errors over summed
reference words (``scripts/summarize_eval.py``).

Caches and outputs
------------------
- Enhanced audio: ``<out>/<name>/<take>/ch<c>/<idx>.wav`` (float WAV, reused
  when present). ``<name>`` defaults to the system; pass a distinct
  ``--name`` per checkpoint. ``<out>/<name>/system.json`` records the system
  and checkpoint, and a run whose checkpoint differs from it is refused, so a
  cache never mixes checkpoints.
- Transcripts: ``<out>/<name>/transcripts.jsonl`` (``TranscriptCache``,
  keyed by system name, ``<take>/ch<c>/<idx>`` and ASR model).
- Rows: ``<out>/<name>/<side>/metrics.jsonl`` (rewritten each run), one per
  item: system, side, take, level, ch, idx, block, item_id, ref, hyp, errors,
  n_ref, S/D/I, lag_used, lag_fallback, plus the metrics. Run settings go to
  ``<out>/<name>/<side>/run_info.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uwse.audio import load, save  # noqa: E402
from uwse.evaluation.asr import TranscriptCache, utterance_counts  # noqa: E402
from uwse.evaluation.metrics import estoi, pesq_wb, si_sdr  # noqa: E402

FS = 16000
PAD_S = 0.25
TEST_IDX = range(35, 58)
DEV_IDX = range(0, 35)
LAG_PSR_MIN_DB = 3.0
ESTOI_BAND = (300.0, 8000.0)
SYSTEMS = ("clean", "S0", "S1", "S2", "S3")
AUDIO_SYSTEMS = ("S0", "S1", "S2")
ENHANCED_SYSTEMS = ("S1", "S2")
NONINTRUSIVE_KEYS = ("dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl", "dnsmos_p808",
                     "squim_stoi", "squim_pesq", "squim_sisdr", "squim_mos")
NAN = float("nan")


# ---------------------------------------------------------------------------
# items, lags, reference
# ---------------------------------------------------------------------------
def load_index(prepared: str) -> list[dict]:
    with open(os.path.join(prepared, "cuts", "index.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_items(rows: list[dict], system: str, side: str, levels: list[str], limit: int | None = None) -> list[dict]:
    """Played rows of the side: the clean take for ``clean``, else the given noisy levels."""
    want = TEST_IDX if side == "test" else DEV_IDX
    want_side = "test" if side == "test" else "train"
    lv = {"clean"} if system == "clean" else set(levels)
    out = [r for r in rows if r["played"] and r["side"] == want_side and r["idx"] in want and r["level"] in lv]
    out.sort(key=lambda r: (levels.index(r["level"]) if r["level"] in levels else -1, r["take"], r["ch"], r["idx"]))
    return out[:limit] if limit else out


def _reliable(r: dict) -> bool:
    if r["level"] == "clean":
        return True
    p = r.get("lag_psr_db")
    return p is not None and np.isfinite(p) and p >= LAG_PSR_MIN_DB


def effective_lags(rows: list[dict]) -> dict[tuple[str, int, int], tuple[int, bool]]:
    """(take, ch, idx) -> (lag used, fell back to the take/channel median)."""
    med: dict[tuple[str, int], int] = {}
    groups: dict[tuple[str, int], list[int]] = {}
    for r in rows:
        if r["played"] and _reliable(r):
            groups.setdefault((r["take"], r["ch"]), []).append(int(r["lag_samples"]))
    for k, v in groups.items():
        med[k] = int(round(float(np.median(v))))
    out = {}
    for r in rows:
        key = (r["take"], r["ch"], r["idx"])
        if _reliable(r):
            out[key] = (int(r["lag_samples"]), False)
        else:
            out[key] = (med.get((r["take"], r["ch"]), int(r["lag_samples"])), True)
    return out


def shift_ref(clean: np.ndarray, lag: int, n: int) -> np.ndarray:
    """``ref[k] = clean[k - lag]`` for k in [0, n), zero outside ``clean``."""
    ref = np.zeros(n, np.float64)
    k = np.arange(n)
    src = k - lag
    ok = (src >= 0) & (src < len(clean))
    ref[ok] = clean[src[ok]]
    return ref


def sentence_interval(x: np.ndarray, pad: int) -> np.ndarray:
    return x[pad: len(x) - pad] if len(x) > 2 * pad else x


def intrusive(est: np.ndarray, ref: np.ndarray, pad: int) -> dict[str, float]:
    e, r = sentence_interval(est, pad), sentence_interval(ref, pad)
    if not np.any(r):
        return {"pesq_wb": NAN, "estoi": NAN, "si_sdr": NAN}
    return {
        "pesq_wb": pesq_wb(e, r, FS),
        "estoi": estoi(e, r, FS, f_lo=ESTOI_BAND[0], f_hi=ESTOI_BAND[1]),
        "si_sdr": si_sdr(e, r),
    }


# ---------------------------------------------------------------------------
# system builders (heavy imports stay here)
# ---------------------------------------------------------------------------
def build_enhancer(system: str, ckpt: str | None, device: str) -> Callable[[np.ndarray], np.ndarray]:
    import torch

    from uwse.adapters import build

    se = build("tfgridnet_urgent25", device=device)
    se.load_pretrained()
    if system == "S2":
        if not ckpt:
            raise SystemExit("S2 needs --ckpt")
        se.load_checkpoint(ckpt)
    se.eval()

    def run(x: np.ndarray) -> np.ndarray:
        y = se.enhance(torch.as_tensor(np.asarray(x, np.float32)))
        return y.detach().cpu().numpy().astype(np.float64)

    return run


def build_asr(system: str, ckpt: str | None, device: str):
    from uwse.evaluation.asr import WhisperASR

    if system == "S3" and not ckpt:
        raise SystemExit("S3 needs --ckpt (a Whisper LoRA checkpoint)")
    return WhisperASR("large-v3", device=device, lora_ckpt=ckpt if system == "S3" else None)


def build_scorer(device: str):
    from uwse.thruster.nonintrusive import NonIntrusive

    return NonIntrusive(device=device)


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------
def _check_system_file(sysdir: str, system: str, ckpt: str | None) -> None:
    os.makedirs(sysdir, exist_ok=True)
    p = os.path.join(sysdir, "system.json")
    meta = {"system": system, "ckpt": os.path.abspath(ckpt) if ckpt else None}
    if os.path.exists(p):
        with open(p) as f:
            old = json.load(f)
        if old != meta:
            raise SystemExit(f"{p} records {old}, this run is {meta}: use another --name")
    else:
        with open(p, "w") as f:
            json.dump(meta, f, indent=1)


def evaluate(
    prepared: str,
    system: str,
    side: str,
    levels: list[str],
    out: str,
    *,
    name: str | None = None,
    ckpt: str | None = None,
    device: str = "cuda",
    limit: int | None = None,
    asr=None,
    scorer: Callable[[np.ndarray], dict] | None = None,
    enhancer: Callable[[np.ndarray], np.ndarray] | None = None,
    normalizer: Callable[[str], str] | None = None,
) -> list[dict]:
    """Score ``system`` on ``side``; writes ``<out>/<name>/<side>/metrics.jsonl`` and returns the rows."""
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}")
    name = name or system
    sysdir = os.path.join(out, name)
    _check_system_file(sysdir, system, ckpt)
    rows = load_index(prepared)
    items = select_items(rows, system, side, levels, limit)
    if not items:
        raise SystemExit(f"no items for system={system} side={side} levels={levels}")
    clean_rows = {(r["ch"], r["idx"]): r for r in rows if r["level"] == "clean"}
    lags = effective_lags(rows)
    pad = int(round(PAD_S * FS))

    audio_metrics = system != "S3"
    if asr is None:
        asr = build_asr(system, ckpt, device)
    if scorer is None and audio_metrics:
        scorer = build_scorer(device)
    if enhancer is None and system in ENHANCED_SYSTEMS:
        enhancer = build_enhancer(system, ckpt, device)
    model_key = getattr(asr, "name", "asr")
    if system == "S3" and ckpt:
        model_key += f"+lora:{os.path.abspath(ckpt)}"
    cache = TranscriptCache(os.path.join(sysdir, "transcripts.jsonl"))

    recs = []
    for r in tqdm(items, desc=f"{name}/{side}"):
        x, fs = load(os.path.join(prepared, r["path"]))
        assert fs == FS, (r["path"], fs)
        utt = f"{r['take']}/ch{r['ch']}/{r['idx']:02d}"
        if system in ENHANCED_SYSTEMS:
            wav = os.path.join(sysdir, r["take"], f"ch{r['ch']}", f"{r['idx']:02d}.wav")
            if os.path.exists(wav):
                y, _ = load(wav)
            else:
                y = np.asarray(enhancer(x), np.float64)
                assert len(y) == len(x), (len(y), len(x))
                os.makedirs(os.path.dirname(wav), exist_ok=True)
                save(wav, y, FS, subtype="FLOAT")
        else:
            y = x
        t = cache.get(name, utt, model_key)
        if t is None:
            t = {"system": name, "utt_id": utt, "model": model_key, **asr.transcribe(y.astype(np.float32))}
            cache.put(t)
        rec = {"system": name, "side": side, "take": r["take"], "level": r["level"], "ch": r["ch"],
               "idx": r["idx"], "block": r["block"], "item_id": r.get("item_id"), "ref": r["text"],
               "hyp": t["text"]}
        if ckpt:
            rec["ckpt"] = os.path.abspath(ckpt)
        if audio_metrics:
            if system in AUDIO_SYSTEMS:
                clean, _ = load(os.path.join(prepared, clean_rows[(r["ch"], r["idx"])]["path"]))
                lag, fb = lags[(r["take"], r["ch"], r["idx"])]
                rec.update(lag_used=lag, lag_fallback=fb)
                rec.update(intrusive(y, shift_ref(clean, lag, len(y)), pad))
            else:
                rec.update(pesq_wb=NAN, estoi=NAN, si_sdr=NAN)
            rec.update(scorer(sentence_interval(y, pad)))
        recs.append(rec)

    counts = utterance_counts([r["ref"] for r in recs], [r["hyp"] for r in recs], normalizer=normalizer)
    for rec, c in zip(recs, counts):
        rec.update(errors=c.errors, n_ref=c.n_ref, subs=c.substitutions, dels=c.deletions, ins=c.insertions)

    sdir = os.path.join(sysdir, side)
    os.makedirs(sdir, exist_ok=True)
    tmp = os.path.join(sdir, "metrics.jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, os.path.join(sdir, "metrics.jsonl"))
    info = {"system": system, "name": name, "side": side, "levels": levels, "ckpt": ckpt, "limit": limit,
            "n_items": len(recs), "pad_s": PAD_S, "estoi_band": ESTOI_BAND, "lag_psr_min_db": LAG_PSR_MIN_DB,
            "asr": asr.info() if hasattr(asr, "info") else None,
            "scorer": scorer.info() if hasattr(scorer, "info") else None}
    with open(os.path.join(sdir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)
    return recs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--side", required=True, choices=("test", "dev"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--name", default=None, help="output folder name (default: the system)")
    ap.add_argument("--levels", default="L1,L2")
    ap.add_argument("--prepared", default="data/prepared")
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    recs = evaluate(a.prepared, a.system, a.side, a.levels.split(","), a.out, name=a.name, ckpt=a.ckpt,
                    device=a.device, limit=a.limit)
    e, n = sum(r["errors"] for r in recs), sum(r["n_ref"] for r in recs)
    print(f"{a.name or a.system}/{a.side}: {len(recs)} items, WER {100 * e / max(n, 1):.2f}% ({e}/{n})")


if __name__ == "__main__":
    main()
