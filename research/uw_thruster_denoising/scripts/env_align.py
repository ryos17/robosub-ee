"""Align takes to the source by correlating 10-ms band-energy envelopes (robust to
stationary thruster noise). Also fits drift (separately on first/second half).
usage: env_align.py make <speech_10min.wav> <out.npy>
       env_align.py <src_env.npy> <session>..."""
import sys, glob, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt
HOP = 0.01
def env(x, fs):
    y = sosfilt(butter(4, [300, 4000], btype="band", fs=fs, output="sos"), x)
    h = int(HOP * fs); n = len(y) // h
    e = np.log10((y[:n*h].reshape(n, h)**2).mean(1) + 1e-12)
    return e
def z(a): a = a - np.median(a); return a / (np.std(a) + 1e-9)
if sys.argv[1] == "make":
    x, fs = sf.read(sys.argv[2]); np.save(sys.argv[3], env(x, fs)); sys.exit()
src = np.load(sys.argv[1])
for sess in sys.argv[2:]:
    X = np.stack([sf.read(sorted(glob.glob(f"{sess}/raw/ch{c}/*.wav"))[0])[0] for c in range(4)])
    e = np.log10(np.mean([10**env(x, 96000) for x in X], 0))
    def best(seg_src, lo_s):
        s = z(seg_src); t = z(e)
        c = np.correlate(t, s, mode="valid") / len(s)
        k = int(np.argmax(c)); far = c.copy(); far[max(0, k-50):k+50] = -9
        return k*HOP - lo_s, c[k], far.max()
    half = len(src) // 2
    a = best(src[:half], 0.0); b = best(src[half:], half*HOP)
    print(f"{sess}: len {len(e)*HOP:.1f} s | start via 1st half {a[0]:.2f} s (r={a[1]:.2f}, 2nd={a[2]:.2f}) | via 2nd half {b[0]:.2f} s (r={b[1]:.2f}, 2nd={b[2]:.2f}) | source ends at {a[0]+len(src)*HOP:.1f} s")
