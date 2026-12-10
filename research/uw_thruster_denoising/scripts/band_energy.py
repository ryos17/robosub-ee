"""Band-energy split and strongest spectral lines, thruster-on vs quiet (usage: band_energy.py <session_dir> <on_start> <on_end> <quiet_start> <quiet_end>)."""
import sys, glob
import numpy as np, soundfile as sf
from scipy.signal import welch

d = sys.argv[1]
on = (float(sys.argv[2]), float(sys.argv[3]))
qu = (float(sys.argv[4]), float(sys.argv[5]))
bands = [(0, 200), (200, 1000), (1000, 4000), (4000, 8000), (8000, 20000), (20000, 48000)]
for f in sorted(glob.glob(d + "/raw/ch*/0.wav")):
    x, sr = sf.read(f)
    ch = f.split("/")[-2]
    for name, (a, b) in (("on", on), ("quiet", qu)):
        seg = x[int(a * sr):int(b * sr)]
        fr, p = welch(seg, sr, nperseg=8192)
        tot = p.sum()
        split = "  ".join(f"{lo//1000 if lo>=1000 else lo}{'k' if lo>=1000 else ''}-{hi//1000}k:{100*p[(fr>=lo)&(fr<hi)].sum()/tot:5.1f}%" for lo, hi in bands)
        top = fr[np.argsort(p)[::-1][:5]]
        print(f"{ch} {name:5s} total {10*np.log10(tot*(fr[1]-fr[0])):6.1f} dB  {split}  peaks Hz {np.round(top).astype(int).tolist()}")
