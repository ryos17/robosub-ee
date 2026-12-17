"""Post-hoc check of why S2's PESQ-WB is far above S1's (paper, Results, S2 paragraph).

For every test item, scores S1 and S2 output against the lag-aligned thrusters-off
reference twice: as is, and after an 8th-order 300 Hz high-pass on the output
(the reference is left as is). Also reports band levels (50-300, 300-1000,
1000-3000, 3000-8000 Hz) of the outputs and the reference, and the
speech-to-pause contrast above 300 Hz: mean frame level (20 ms) over the
reference's speech frames (within 20 dB of its peak frame) minus that over its
quiet frames (more than 35 dB below the peak). A larger contrast than the
reference's means the reverberant tails and pauses are suppressed. Needs the enhanced
wavs that scripts/evaluate.py writes under runs/eval/<system>/<take>/ (lambda1).

    python scripts/analyze_s2_pesq.py
"""
import argparse
import os
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import evaluate as E  # noqa: E402
from uwse.audio import load  # noqa: E402

BANDS = ((50, 300), (300, 1000), (1000, 3000), (3000, 8000))


def band_db(x, fs):
    f, p = welch(x, fs, nperseg=1024)
    return [10 * np.log10(p[(f >= lo) & (f < hi)].mean() + 1e-20) for lo, hi in BANDS]


def contrast_db(y, ref, hop=320):
    n = min(len(y), len(ref)) // hop

    def fr(x):
        return 10 * np.log10(np.mean(x[:n * hop].reshape(n, hop) ** 2, 1) + 1e-20)

    e, rr = fr(y), fr(ref)
    sp, q = rr > rr.max() - 20, rr < rr.max() - 35
    if not sp.any() or not q.any():
        return float("nan"), float("nan")
    return float(e[sp].mean() - e[q].mean()), float(rr[sp].mean() - rr[q].mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prepared", default=os.path.join(ROOT, "data", "prepared"))
    ap.add_argument("--eval-dir", default=os.path.join(ROOT, "runs", "eval"))
    a = ap.parse_args(argv)
    rows = E.load_index(a.prepared)
    lags = E.effective_lags(rows)
    clean = {(r["ch"], r["idx"]): r for r in rows if r["level"] == "clean"}
    items = E.select_items(rows, "S1", "test", ["L1", "L2"])
    sos = butter(8, 300, btype="highpass", fs=E.FS, output="sos")
    pad = int(round(E.PAD_S * E.FS))
    acc, bands, con = {}, {}, {}
    for r in tqdm(items, desc="items"):
        c, _ = load(os.path.join(a.prepared, clean[(r["ch"], r["idx"])]["path"]))
        for s in ("S1", "S2"):
            y, _ = load(os.path.join(a.eval_dir, s, r["take"], f"ch{r['ch']}", f"{r['idx']:02d}.wav"))
            ref = E.shift_ref(c, lags[(r["take"], r["ch"], r["idx"])][0], len(y))
            bands.setdefault((s, r["level"]), []).append(band_db(y, E.FS))
            bands.setdefault(("ref", r["level"]), []).append(band_db(ref, E.FS))
            hp_y, hp_ref = sosfiltfilt(sos, y), sosfiltfilt(sos, ref)
            con.setdefault((s, r["level"]), []).append(contrast_db(hp_y[pad:-pad], hp_ref[pad:-pad]))
            for tag, yy in ((s, y), (s + "_hp300", hp_y)):
                acc.setdefault((tag, r["level"]), []).append(E.intrusive(yy, ref, pad))
    print("mean intrusive metrics against the thrusters-off reference")
    for k in sorted(acc):
        v = acc[k]
        print(k, len(v), " ".join(f"{m}={np.nanmean([d[m] for d in v]):.3f}" for m in ("pesq_wb", "estoi", "si_sdr")))
    print("speech-minus-quiet frame contrast above 300 Hz (dB): output, reference")
    for k in sorted(con):
        print(k, np.round(np.nanmean(np.array(con[k]), 0), 1))
    print("mean band level (dB, Welch), bands", BANDS)
    for k in sorted(bands):
        print(k, np.round(np.mean(bands[k], 0), 1))


if __name__ == "__main__":
    main()
