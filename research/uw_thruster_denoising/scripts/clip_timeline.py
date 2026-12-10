"""Per-second clip fraction and RMS per channel (usage: clip_timeline.py <session_dir>)."""
import sys, glob
import numpy as np, soundfile as sf

d = sys.argv[1]
chans = {}
for f in sorted(glob.glob(d + "/raw/ch*/0.wav")):
    x, sr = sf.read(f, dtype="int32")
    chans[f.split("/")[-2]] = (x.astype(np.int64) >> 8, sr)
fs = 2 ** 23
n = min(len(x) for x, _ in chans.values()) // sr
print("sec  " + "  ".join(f"{c}: clip%  rms" for c in chans))
for s in range(n):
    row = []
    for c, (x, sr) in chans.items():
        seg = x[s * sr:(s + 1) * sr]
        clip = 100 * np.mean(np.abs(seg) >= fs - 2)
        rms = 20 * np.log10(np.sqrt(np.mean((seg / fs) ** 2)) + 1e-12)
        row.append(f"{clip:6.2f} {rms:6.1f}")
    print(f"{s:3d}  " + "   ".join(row))
