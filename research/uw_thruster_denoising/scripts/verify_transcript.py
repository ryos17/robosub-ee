"""Verify speech_10min's transcript: text vs LibriSpeech .trans.txt, and timing vs audio
(the resampled source flac is correlated against the wav at each claimed start).
Run from anywhere: python research/uw_thruster_denoising/scripts/verify_transcript.py"""
import json, glob, os, numpy as np, soundfile as sf
from scipy.signal import resample_poly, correlate
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "uw_speech_enhancement", "data")
idx = json.load(open(f"{B}/bench/thruster/speech_10min.json"))
wav, fs = sf.read(f"{B}/bench/thruster/speech_10min.wav", dtype="float64")
tsv = [l.rstrip("\n").split("\t") for l in open(f"{B}/bench/thruster/speech_10min_transcript.tsv")][1:]
trans = {}
for f in glob.glob(f"{B}/librispeech/LibriSpeech/*/*/*/*.trans.txt"):
    for l in open(f):
        k, t = l.rstrip("\n").split(" ", 1); trans[k] = t
bad_text = bad_tsv = bad_align = 0; worst = []
for u, row in zip(idx["utterances"], tsv):
    if trans.get(u["item_id"]) != u["transcript"]: bad_text += 1; print("TEXT MISMATCH", u["item_id"])
    if row[3] != u["item_id"] or row[5] != u["transcript"] or abs(float(row[1]) - u["start_s"]) > 1e-3: bad_tsv += 1
    spk, ch, _ = u["item_id"].split("-")
    src, sr = sf.read(glob.glob(f"{B}/librispeech/LibriSpeech/*/{spk}/{ch}/{u['item_id']}.flac")[0], dtype="float64")
    ref = resample_poly(src, fs, sr)
    s0 = int(round(u["start_s"] * fs)); n = int(round((u["end_s"] - u["start_s"]) * fs))
    seg = wav[s0 - 2400: s0 + n + 2400]          # +-50 ms search
    c = correlate(seg, ref, mode="valid", method="fft")
    lag = int(np.argmax(np.abs(c))) - 2400
    a = seg[2400 + lag: 2400 + lag + len(ref)]; m = min(len(a), len(ref))
    r = np.dot(a[:m], ref[:m]) / (np.linalg.norm(a[:m]) * np.linalg.norm(ref[:m]) + 1e-20)
    dur_err = n - len(ref)
    worst.append((r, u["idx"], lag, dur_err))
    if r < 0.99 or abs(lag) > 48 or abs(dur_err) > 48: bad_align += 1
    # silence outside utterances check is done below
worst.sort()
print(f"utterances {len(worst)}  text mismatches {bad_text}  tsv/json mismatches {bad_tsv}  bad alignment {bad_align}")
print("lowest correlations (r, idx, lag_samples, len_err_samples):", [(round(r,4), i, l, d) for r, i, l, d in worst[:5]])
print("max |lag| samples:", max(abs(w[2]) for w in worst), " max |len err|:", max(abs(w[3]) for w in worst))
# energy outside utterances (excluding chirps) should be ~silent
mask = np.ones(len(wav), bool)
for u in idx["utterances"]: mask[int(u["start_s"]*fs):int(u["end_s"]*fs)] = False
for c in idx["alignment_chirps_s"]: mask[int(c*fs):int((c+0.25)*fs)+1] = False
rms_out = 20*np.log10(np.sqrt(np.mean(wav[mask]**2)) + 1e-20); rms_in = 20*np.log10(np.sqrt(np.mean(wav[~mask]**2)))
print(f"rms inside utterances/chirps {rms_in:.1f} dBFS, outside {rms_out:.1f} dBFS")
