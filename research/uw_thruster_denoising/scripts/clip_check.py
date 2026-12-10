"""Clipping / level check for whisper_ivc raw recordings (usage: clip_check.py <session_dir>...)."""
import sys, glob
import numpy as np, soundfile as sf

for d in sys.argv[1:]:
    print("==", d)
    for f in sorted(glob.glob(d + "/raw/ch*/0.wav")):
        info = sf.info(f)
        x, sr = sf.read(f, dtype="int32")
        bits = 24 if info.subtype == "PCM_24" else 16 if info.subtype == "PCM_16" else 32
        x = x.astype(np.int64) >> (32 - bits)
        fs = 2 ** (bits - 1)
        a = np.abs(x)
        pk = a.max()
        near_fs = int((a >= fs - 2).sum())
        mx, mn = int(x.max()), int(x.min())
        n_mx, n_mn = int((x == mx).sum()), int((x == mn).sum())
        # longest run of identical consecutive samples at the extremes (flat tops)
        ext = (x == mx) | (x == mn)
        run = best = 0
        for v in ext:
            run = run + 1 if v else 0
            best = max(best, run)
        rms = np.sqrt(np.mean((x / fs) ** 2))
        ch = f.split("/")[-2]
        print(f"  {ch} {sr} Hz {info.subtype} {len(x)/sr:6.1f}s  peak {20*np.log10(pk/fs):6.2f} dBFS"
              f"  rms {20*np.log10(rms+1e-12):6.1f} dBFS  >=FS-2: {near_fs}"
              f"  max {mx/fs:+.4f} x{n_mx}  min {mn/fs:+.4f} x{n_mn}  longest flat-top {best}")
