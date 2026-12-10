"""Per-level thruster noise vs speech, per channel.
Noise level = median of 1-s RMS over the loudest contiguous 'on' seconds
(seconds within 6 dB of the session's 90th-percentile 1-s RMS), so the
thruster-off lead-in/tail is excluded. Speech level = active speech level
(mean power of 1-s windows within 15 dB of the loudest), 300 Hz-8 kHz band
applied to both for an apples-to-apples SNR.
usage: snr_levels.py <speech_session> <level1_session> ... """
import sys, glob, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt
def load(sess):
    chans = []
    for c in range(4):
        x, sr = sf.read(sorted(glob.glob(f"{sess}/raw/ch{c}/*.wav"))[0], dtype="float64")
        chans.append(x)
    n = min(map(len, chans)); return np.stack([c[:n] for c in chans]), sr
SOS = None
def sec_pow(x, sr):
    global SOS
    if SOS is None: SOS = butter(4, [300, 8000], btype="band", fs=sr, output="sos")
    y = sosfilt(SOS, x, axis=-1); n = y.shape[1] // sr
    return (y[:, :n*sr].reshape(4, n, sr) ** 2).mean(-1)  # (4, n_sec)
def db(p): return 10*np.log10(p + 1e-20)
sp, sr = load(sys.argv[1]); P = sec_pow(sp, sr)
speech = []
for c in range(4):
    d = db(P[c]); act = P[c][d > d.max() - 15]; speech.append(db(act.mean()))
print(f"speech {sys.argv[1]}: active level dBFS (300-8k) " + "  ".join(f"ch{c} {speech[c]:6.1f}" for c in range(4)))
print(f"{'session':22s} on_s " + " ".join(f"  ch{c}_noise  ch{c}_SNR" for c in range(4)))
for s in sys.argv[2:]:
    x, sr = load(s); P = sec_pow(x, sr)
    tot = db(P.mean(0)); thr = np.percentile(tot, 90) - 6; on = tot > thr
    row = []
    for c in range(4):
        nl = db(np.median(P[c][on])); row.append(f"  {nl:8.1f}  {speech[c]-nl:+7.1f}")
    print(f"{s:22s} {on.sum():4d} " + " ".join(row))
