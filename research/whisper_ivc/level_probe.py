"""Read ~2 s from each Daisy via daisy_stream and print per-channel RMS/peak dBFS.
Quick check of the input level / firmware gain. Stop stream_transcribe first (one
process can hold the boards). Run: python level_probe.py"""
import sys, time, glob, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import daisy_stream as ds
for port in sorted(glob.glob("/dev/serial/by-id/usb-Electrosmith*")):
    s = ds.Stream(port)
    if s is None:
        print([n for n in dir(ds) if not n.startswith("_")]); break
    chunks, n, t0 = [], 0, time.time()
    for pcm, rate, bits in s.batches():
        chunks.append(pcm); n += len(pcm)
        if n > 2 * 96000 or time.time() - t0 > 5: break
    s.close()
    x = np.concatenate(chunks)[48000:]
    for c in range(2):
        r = 20*np.log10(np.sqrt(np.mean(x[:, c]**2)) + 1e-12); p = 20*np.log10(np.max(np.abs(x[:, c])) + 1e-12)
        print(f"{port[-17:-5]} ch{c}: rms {r:6.1f} dBFS  peak {p:6.1f} dBFS  ({rate} Hz, {bits} bit)")
