"""Print summary tables of scripts/evaluate.py outputs (plan Task 3.2).

    python scripts/summarize_eval.py [--out runs/eval] [--side test] [--per-channel]

Reads every ``<out>/<name>/<side>/metrics.jsonl`` and prints, per system and
level (and per channel with ``--per-channel``): item count, corpus WER (summed
errors over summed reference words, in %), and the means of pesq_wb, estoi,
si_sdr, dnsmos_ovrl, squim_pesq and squim_mos (NaN-skipping; "-" when a
system has no such metric). Torch-free. Means only; confidence intervals are
for scripts/make_results.py.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os

COLS = ("pesq_wb", "estoi", "si_sdr", "dnsmos_ovrl", "squim_pesq", "squim_mos")
SYS_ORDER = {"clean": 0, "S0": 1, "S1": 2, "S2": 3, "S3": 4}
LEVEL_ORDER = {"clean": 0, "L1": 1, "L2": 2}


def load_rows(out: str, side: str) -> list[dict]:
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "*", side, "metrics.jsonl"))):
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def _mean(vals):
    v = [x for x in vals if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    return sum(v) / len(v) if v else None


def summarize(rows: list[dict], per_channel: bool = False) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["system"], r["level"]) + ((r["ch"],) if per_channel else ())
        groups.setdefault(key, []).append(r)
    out = []
    for key in sorted(groups, key=lambda k: (SYS_ORDER.get(k[0], 9), k[0], LEVEL_ORDER.get(k[1], 9)) + k[2:]):
        g = groups[key]
        e, n = sum(r["errors"] for r in g), sum(r["n_ref"] for r in g)
        s = {"system": key[0], "level": key[1], "n": len(g), "wer": 100.0 * e / n if n else None}
        if per_channel:
            s["ch"] = key[2]
        for c in COLS:
            s[c] = _mean(r.get(c) for r in g)
        out.append(s)
    return out


def format_table(summary: list[dict], per_channel: bool = False) -> str:
    head = ["system", "level"] + (["ch"] if per_channel else []) + ["n", "WER%"] + list(COLS)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in summary:
        cells = [s["system"], s["level"]] + ([str(s["ch"])] if per_channel else []) + [str(s["n"])]
        cells.append("-" if s["wer"] is None else f"{s['wer']:.1f}")
        for c in COLS:
            v = s[c]
            cells.append("-" if v is None else (f"{v:.1f}" if c == "si_sdr" else f"{v:.2f}"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--side", default="test", choices=("test", "dev"))
    ap.add_argument("--per-channel", action="store_true")
    a = ap.parse_args(argv)
    rows = load_rows(a.out, a.side)
    if not rows:
        raise SystemExit(f"no metrics under {a.out}/*/{a.side}/")
    print(f"## {a.side} side, per system x level")
    print(format_table(summarize(rows)))
    if a.per_channel:
        print(f"\n## {a.side} side, per system x level x channel")
        print(format_table(summarize(rows, True), True))


if __name__ == "__main__":
    main()
