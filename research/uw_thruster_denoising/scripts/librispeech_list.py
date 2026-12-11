"""Write the LibriSpeech training-speech list for the thruster study (plan Task 4.1).

Reads train-clean-100 and train-clean-360 (read-only; on lambda1 they live under
/datasets/speech/LibriSpeech, which must never be written to) and writes one JSON
row per utterance to ``data/librispeech_train.jsonl``::

    {"path": ".../103-1240-0000.flac", "utt_id": "103-1240-0000", "subset": "train-clean-100",
     "dur_s": 14.085, "text": "CHAPTER ONE MISSUS RACHEL LYNDE IS SURPRISED ..."}

Usage (project root)::

    python scripts/librispeech_list.py --root /datasets/speech/LibriSpeech \\
        --subsets train-clean-100 train-clean-360 --out data/librispeech_train.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import soundfile as sf
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _refuse_datasets(path: str) -> None:
    p = os.path.abspath(path)
    if p == "/datasets" or p.startswith("/datasets/"):
        raise SystemExit(f"refusing to write under /datasets/: {path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="/datasets/speech/LibriSpeech")
    ap.add_argument("--subsets", nargs="+", default=["train-clean-100", "train-clean-360"])
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "librispeech_train.jsonl"))
    args = ap.parse_args(argv)
    _refuse_datasets(args.out)

    rows = []
    for sub in args.subsets:
        base = os.path.join(args.root, sub)
        trans: dict[str, str] = {}
        for p in glob.glob(os.path.join(base, "*", "*", "*.trans.txt")):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    uid, _, text = line.strip().partition(" ")
                    if uid:
                        trans[uid] = text
        files = sorted(glob.glob(os.path.join(base, "*", "*", "*.flac")))
        if not files:
            raise SystemExit(f"no .flac under {base}")
        for f in tqdm(files, desc=sub):
            uid = os.path.splitext(os.path.basename(f))[0]
            if uid not in trans:
                print(f"[warn] no transcript for {uid}", file=sys.stderr)
                continue
            info = sf.info(f)
            rows.append({"path": f, "utt_id": uid, "subset": sub,
                         "dur_s": round(info.frames / info.samplerate, 4), "text": trans[uid]})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    os.replace(tmp, args.out)
    hours = sum(r["dur_s"] for r in rows) / 3600
    print(f"wrote {len(rows)} utterances, {hours:.1f} h -> {args.out}")


if __name__ == "__main__":
    main()
