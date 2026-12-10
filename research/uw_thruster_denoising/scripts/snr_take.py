"""SNR of a speech+thruster take against the clean (no-thruster) take.
Speech power: clean take, inside utterances. Noise power: thruster take, inside the
1-s inter-utterance gaps (trimmed 0.2 s each side; 5-s block gaps with chirps skipped).
Both 300 Hz-8 kHz. Offsets found by cross-correlating against the source head.
usage: snr_take.py <clean_sess> <noisy_sess> <src_head30.wav> <speech_10min.json> [clean_off noisy_off]"""
import sys, glob, json, numpy as np, soundfile as sf
from scipy.signal import resample_poly, correlate, butter, sosfilt
clean_s, noisy_s, srcp, idxp = sys.argv[1:5]
idx = json.load(open(idxp)); src, sfs = sf.read(srcp); U = idx["utterances"]
def load(s, off=None):
    ch = [sf.read(sorted(glob.glob(f"{s}/raw/ch{c}/*.wav"))[0]) for c in range(4)]
    fs = ch[0][1]; n = min(len(c[0]) for c in ch); X = np.stack([c[0][:n] for c in ch])
    y = resample_poly(X.mean(0)[:int(150*fs)], sfs, fs)
    if off is None: off = int(np.argmax(np.abs(correlate(y, src, mode="valid", method="fft")))) / sfs
    Y = sosfilt(butter(4, [300, 8000], btype="band", fs=fs, output="sos"), X, axis=-1)
    return Y, fs, off, n
def mask(n, fs, off, kind):
    m = np.zeros(n, bool)
    if kind == "speech":
        for u in U: m[int((off+u["start_s"])*fs):int((off+u["end_s"])*fs)] = True
    else:
        for a, b in zip(U, U[1:]):
            if b["start_s"] - a["end_s"] < 1.5:
                m[int((off+a["end_s"]+0.2)*fs):int((off+b["start_s"]-0.2)*fs)] = True
    return m
OFF = [float(a) for a in sys.argv[5:7]] if len(sys.argv) > 6 else [None, None]  # optional clean/noisy offsets (from env_align.py)
Yc, fs, oc, nc = load(clean_s, OFF[0]); Yn, fs2, on, nn = load(noisy_s, OFF[1])
ms = mask(nc, fs, oc, "speech"); mg = mask(nn, fs2, on, "gap")
peak = [20*np.log10(np.max(np.abs(sf.read(sorted(glob.glob(f"{noisy_s}/raw/ch{c}/*.wav"))[0])[0]))) for c in range(4)]
print(f"{noisy_s}: {nn/fs2:.1f} s, source offset {on:.2f} s, complete={nn/fs2 >= on + idx['duration_s'] - 3.3}")
snrs = []
for c in range(4):
    ps = np.mean(Yc[c][ms]**2); pn = np.mean(Yn[c][mg]**2); snrs.append(10*np.log10(ps/pn))
    print(f"  ch{c}: peak {peak[c]:6.1f} dBFS  noise {10*np.log10(pn):6.1f}  speech(clean) {10*np.log10(ps):6.1f}  SNR {snrs[-1]:+6.1f} dB")
print(f"  mean SNR {np.mean(snrs):+.1f} dB")
# stability: noise level per minute on ch-mean
per = []
for k in range(int(nn/fs2//60)):
    seg = mg.copy(); seg[:k*60*fs2] = False; seg[(k+1)*60*fs2:] = False
    if seg.any(): per.append(round(10*np.log10(np.mean(Yn[:, seg]**2)), 1))
print("  noise per minute (all ch, dBFS):", per)
