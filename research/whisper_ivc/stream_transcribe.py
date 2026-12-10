"""Live Whisper transcription of the Daisy hydrophone streams.

Run (terminal CLI, the default):
    python stream_transcribe.py --model large-v3 --channel 0
    python stream_transcribe.py --continuous --window 10 --channel mix
The CLI prints transcriptions as they finish plus a periodic per-channel
spectrum sparkline (the '*' marks the listened channel); Ctrl-C stops (and,
in manual mode, transcribes the take). `--help` lists every option.

Run the browser UI instead:
    python stream_transcribe.py --web        (then open http://<orin>:7860)

- Pick a whisper model and load it (nothing runs before). CLI: --model.
  With no model loaded, recording still works: it saves the native-rate
  raw per-channel fragments only and skips transcription. In the UI just
  hit start without loading a model; on the CLI pass --no-model.
- Two modes:
    manual     — the whole take is transcribed when you stop (Ctrl-C / Stop).
    continuous — audio is cut into window-length chunks, each transcribed.
- Every processed segment is saved to data/<year_date_time>/ as
  ch<C>_<N>.wav (C = the selected channel) or mix_<N>.wav for the channel
  mix, with its transcription in the matching .txt — byte-identical to what
  whisper heard (channel select -> resample to 16 kHz -> normalize ->
  optional denoise -> normalize). With no model loaded these whisper
  segments and .txt files are not written (raw fragments only).
- Each window's untouched audio is also written per channel, one mono file
  per hydrophone, to data/<session>/raw/ch<C>/<N>.wav at the NATIVE sample
  rate and bit depth (up to 96 kHz / 24-bit) — the highest-fidelity record,
  pinger band intact. N is the window index: manual mode records one
  fragment (0.wav); continuous mode records 0.wav, 1.wav, ... one per
  window (they concatenate back into the full take), matching the ch<C>_<N>
  whisper segments.
- Config (channel 0-3/mix, denoise, mode, window, rate, bits) is set by CLI
  flags at launch, or changeable live in the UI; rate/bits are pushed to the
  boards (not while recording).
- A log-scale spectrogram streams for every channel, one row each, up to
  the stream's Nyquist (48 kHz at the full rate: pings visible). The
  channel(s) whisper is listening to (the selected channel, or all on
  'mix') are outlined with a box.
"""
import argparse
import glob
import json
import math
import os
import sys
import threading
import time
import wave

import numpy as np
import torch
import uvicorn
import whisper
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from scipy.signal import resample_poly

import daisy_stream

WHISPER_RATE = 16000       # whisper's fixed input rate
SB_CACHE = os.path.expanduser("~/.cache/speechbrain")
SPECTRUM_N = 2048          # FFT window (Audacity default, Hann)
SPECTRUM_BINS = 256        # log-spaced display bins (CLI sparkline)
SPECTRUM_PAD = 2           # Audacity default zero-padding factor -> 4096 FFT


def pcm_bytes(pcm, bits):
    """Float [-1,1] (N,2) -> little-endian PCM bytes at the stream's depth.

    Inverts daisy_stream's decode exactly, so the WAV holds the same ints
    the board sent."""
    if bits == 16:
        return np.round(pcm * 32768.0).clip(-32768, 32767) \
                 .astype("<i2").tobytes()
    v = np.round(pcm * 8388608.0).clip(-8388608, 8388607).astype("<i4")
    return np.frombuffer(v.tobytes(), np.uint8).reshape(-1, 4)[:, :3].tobytes()


def normalize(x):
    return x / max(np.abs(x).max(), 1e-6) * 0.9


# ----------------------------------------------------------------- audio in
class Boards:
    """Reader threads for every connected stream_audio board."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest = {ch: np.zeros(SPECTRUM_N, np.float32) for ch in range(4)}
        self.rec = {}          # board serial -> list of (N,2) arrays
        self.rec_counts = {}
        self.recording = False
        self.shutting_down = False   # suppress reader-death noise on teardown
        self.stats = {"samples": 0, "dropped": 0,
                      "rate": daisy_stream.DEFAULT_RATE,
                      "bits": daisy_stream.DEFAULT_BITS}
        self.connected = []
        self.streams = {}      # board serial -> daisy_stream.Stream
        self.raw_paths = []    # raw fragment WAVs written this session
        for serial_no, chans in daisy_stream.BOARDS.items():
            hits = glob.glob(f"/dev/serial/by-id/*{serial_no}*")
            if hits:
                self.connected.append((serial_no, chans))
                threading.Thread(target=self._reader,
                                 args=(serial_no, chans, hits[0]),
                                 daemon=True).start()

    def _reader(self, serial_no, chans, port):
        stream = daisy_stream.Stream(port)
        self.streams[serial_no] = stream
        try:  # noqa: E722 (clean message, not a traceback)
            # batches, not frames: per-frame Python work (3000 frames/s at
            # 96 kHz across both boards) starves the readers under GIL load
            # and overflows the kernel serial buffer -> host-side drops.
            for pcm, rate, bits in stream.batches(self.stats):
                with self.lock:
                    for i, ch in enumerate(chans):
                        self.latest[ch] = np.concatenate(
                            [self.latest[ch], pcm[:, i]])[-SPECTRUM_N:]
                    if self.recording:
                        # Just buffer; the raw WAVs are written per window in
                        # process() so the reader hot path does no disk I/O.
                        self.rec.setdefault(serial_no, []).append(pcm)
                        self.rec_counts[serial_no] = \
                            self.rec_counts.get(serial_no, 0) + len(pcm)
        except Exception as e:
            # a silently-dead reader looks like "0 drops": make it loud, but
            # a clean one-liner (not a traceback). shutting_down suppresses
            # the expected death when we're tearing the boards down on stop.
            if not self.shutting_down:
                print(f"READER DIED: board {serial_no} ({port}): {e} -- "
                      "restart (did the board reboot/reflash?)", flush=True)

    @property
    def rate(self):
        return self.stats["rate"]

    @property
    def bits(self):
        return self.stats["bits"]

    def configure(self, rate=None, bits=None):
        for stream in self.streams.values():
            stream.configure(rate=rate, bits=bits)

    def channels_available(self):
        return sorted(ch for _, chans in self.connected for ch in chans)

    def start_recording(self, session_dir):
        with self.lock:
            self.rec = {}
            self.rec_counts = {}
            self.raw_paths = []
            self.recording = True

    def stop_recording(self):
        """Stop recording; returns the raw fragment WAVs written so far."""
        with self.lock:
            self.recording = False
        return list(self.raw_paths)

    def save_raw(self, session_dir, chans, n):
        """Write one native-rate mono fragment per channel for window `n`:
        data/<session>/raw/ch<C>/<n>.wav. Manual mode has a single window
        (0.wav); continuous mode writes 0.wav, 1.wav, ... one per window,
        so the fragments concatenate back into the full recording."""
        rate, bits = self.rate, self.bits
        for ch in sorted(chans):
            ch_dir = os.path.join(session_dir, "raw", f"ch{ch}")
            os.makedirs(ch_dir, exist_ok=True)
            path = os.path.join(ch_dir, f"{n}.wav")
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(bits // 8)
                w.setframerate(rate)
                w.writeframes(pcm_bytes(chans[ch], bits))
            self.raw_paths.append(path)

    def take(self, n_samples=None):
        """Pop recorded audio, aligned across boards. Returns {ch: mono}."""
        with self.lock:
            if not self.rec_counts:
                return {}
            avail = min(self.rec_counts.values())
            take = avail if n_samples is None else min(n_samples, avail)
            if take <= 0:
                return {}
            out = {}
            for serial_no, chans in self.connected:
                if serial_no not in self.rec:
                    return {}
                cat = np.concatenate(self.rec[serial_no])
                for i, ch in enumerate(chans):
                    out[ch] = cat[:take, i]
                rest = cat[take:]
                self.rec[serial_no] = [rest] if len(rest) else []
                self.rec_counts[serial_no] = len(rest)
            return out

    def recorded_seconds(self):
        with self.lock:
            if not self.rec_counts:
                return 0.0
            return min(self.rec_counts.values()) / self.rate


# ----------------------------------------------------------------- pipeline
class Engine:
    def __init__(self):
        self.boards = Boards()
        self.model = None
        self.model_name = None
        self.busy = ""
        self.denoisers = {}
        self.cfg = {"channel": "0", "denoise": "off",
                    "mode": "manual", "window": 10.0}
        self.session_dir = None
        self.seg_n = 0
        self.events = []       # append-only (seq, event) log; bounded
        self.ev_seq = 0        # monotonic count of events ever emitted
        self.ev_lock = threading.Lock()
        self._cont_thread = None
        self.echo = True       # web: echo raw events to the server console

    # ---- messaging
    def emit(self, type_, **kw):
        if self.echo:
            print(f"[{time.strftime('%H:%M:%S')}] {type_}: {kw}", flush=True)
        with self.ev_lock:
            self.events.append((self.ev_seq, {"type": type_, **kw}))
            self.ev_seq += 1
            if len(self.events) > 2000:          # bound memory; keep newest
                del self.events[:len(self.events) - 1000]

    def events_since(self, cursor):
        """Return (events with seq >= cursor, next cursor). Non-destructive:
        a websocket that drops mid-transcription (the GIL-heavy whisper call
        stalls the async loop) and reconnects replays the retained history
        from cursor 0 instead of losing events. Each event carries its _seq
        so clients can dedupe replays."""
        with self.ev_lock:
            out = [{**ev, "_seq": s} for s, ev in self.events if s >= cursor]
            return out, self.ev_seq

    # ---- model / denoiser
    def load_model(self, name):
        self.busy = f"loading {name}..."
        try:
            if self.model is not None:
                del self.model
                self.model = None
                torch.cuda.empty_cache()
            self.model = whisper.load_model(name, device="cuda")
            self.model_name = name
            self.emit("log", text=f"model {name} loaded "
                      f"({torch.cuda.memory_allocated() / 1e9:.1f} GB)")
        except Exception as e:
            self.emit("log", text=f"model load failed: {e}")
        finally:
            self.busy = ""

    def unload_model(self):
        import gc
        if self.boards.recording:
            self.emit("log", text="stop recording before clearing the model")
            return
        self.model = None
        self.model_name = None
        self.denoisers = {}
        gc.collect()
        torch.cuda.empty_cache()
        self.emit("log", text=f"GPU cleared "
                  f"({torch.cuda.memory_allocated() / 1e9:.2f} GB still "
                  f"allocated)")

    def get_denoiser(self, kind):
        if kind == "off":
            return lambda x: x
        if kind in self.denoisers:
            return self.denoisers[kind]
        self.busy = f"loading denoiser {kind}..."
        try:
            if kind == "metricgan":
                from speechbrain.inference.enhancement import \
                    SpectralMaskEnhancement
                m = SpectralMaskEnhancement.from_hparams(
                    "speechbrain/metricgan-plus-voicebank",
                    savedir=os.path.join(SB_CACHE, "metricgan-plus-voicebank"),
                    run_opts={"device": "cuda"})

                def run(x):
                    wav = torch.from_numpy(
                        np.ascontiguousarray(x)).unsqueeze(0).cuda()
                    with torch.no_grad():
                        return m.enhance_batch(
                            wav, lengths=torch.ones(1)).squeeze(0).cpu().numpy()
            else:  # sepformer
                from speechbrain.inference.separation import \
                    SepformerSeparation
                m = SepformerSeparation.from_hparams(
                    "speechbrain/sepformer-wham16k-enhancement",
                    savedir=os.path.join(SB_CACHE,
                                         "sepformer-wham16k-enhancement"),
                    run_opts={"device": "cuda"})

                def run(x):
                    wav = torch.from_numpy(
                        np.ascontiguousarray(x)).unsqueeze(0).cuda()
                    with torch.no_grad():
                        return m.separate_batch(
                            wav)[:, :, 0].squeeze(0).cpu().numpy()
            self.denoisers[kind] = run
            return run
        finally:
            self.busy = ""

    # ---- record / process
    def select_mono(self, chans):
        ch = self.cfg["channel"]
        if ch == "mix":
            return np.mean(list(chans.values()), axis=0)
        return chans.get(int(ch))

    def process(self, chans):
        """one window: save raw fragments -> channel select -> 16 kHz ->
        normalize -> denoise -> save whisper segment + asr. With no model
        loaded it stops after writing the native-rate raw fragments
        (record-only): no whisper segment, no .txt, no transcription."""
        n = self.seg_n
        self.seg_n += 1

        # Native-rate raw fragment(s) for this window, all channels:
        # raw/ch<C>/<n>.wav (n == the whisper segment index below).
        self.boards.save_raw(self.session_dir, chans, n)

        if self.model is None:
            # Record-only: the native-rate raw fragments above are the whole
            # job. There's no model to run, so skip the whisper segment
            # (16 kHz / normalize / denoise) and transcription entirely.
            self.emit("log", text=f"recorded window #{n} (raw only, no model)")
            return

        raw = self.select_mono(chans)
        rate = self.boards.rate
        if raw is None or len(raw) < rate // 2:
            self.emit("log", text="segment too short / channel missing")
            return
        if rate != WHISPER_RATE:
            g = math.gcd(rate, WHISPER_RATE)
            raw = resample_poly(raw, WHISPER_RATE // g, rate // g)
        raw = raw.astype(np.float32)
        mono = normalize(self.get_denoiser(self.cfg["denoise"])(normalize(raw)))

        ch = self.cfg["channel"]
        stem = "mix" if ch == "mix" else f"ch{int(ch)}"
        base = f"{stem}_{n}"
        wav_path = os.path.join(self.session_dir, base + ".wav")
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(WHISPER_RATE)
            w.writeframes((mono * 32767).astype("<i2").tobytes())

        self.busy = f"transcribing {base}.wav..."
        t0 = time.time()
        try:
            result = self.model.transcribe(mono, fp16=True, language="en",
                                           condition_on_previous_text=False)
            text = result["text"].strip()
        finally:
            self.busy = ""
        with open(os.path.join(self.session_dir, base + ".txt"), "w") as f:
            f.write(text + "\n")
        self.emit("transcript", n=n, name=base,
                  secs=round(len(mono) / WHISPER_RATE, 1),
                  asr=round(time.time() - t0, 1), text=text,
                  wav=wav_path)

    def start(self):
        if self.model is None:
            self.emit("log", text="no model loaded -- recording raw audio "
                      "only (no transcription)")
        self.session_dir = os.path.join("data",
                                        time.strftime("%Y_%m%d_%H%M%S"))
        os.makedirs(self.session_dir, exist_ok=True)
        self.seg_n = 0
        self.boards.start_recording(self.session_dir)
        self.emit("log", text=f"recording -> {self.session_dir}/ "
                  f"(mode={self.cfg['mode']}, "
                  f"{self.boards.rate} Hz / {self.boards.bits}-bit raw)")
        if self.cfg["mode"] == "continuous":
            self._cont_thread = threading.Thread(target=self._cont_loop,
                                                 daemon=True)
            self._cont_thread.start()

    def _cont_loop(self):
        rate = self.boards.rate
        target = int(float(self.cfg["window"]) * rate)
        while self.boards.recording:
            if self.boards.recorded_seconds() * rate >= target:
                chans = self.boards.take(target)
                if chans:
                    self.process(chans)
            else:
                time.sleep(0.2)

    def stop(self):
        was_continuous = self.cfg["mode"] == "continuous"
        self.boards.stop_recording()
        if self._cont_thread:
            self._cont_thread.join(timeout=30)
            self._cont_thread = None
        chans = self.boards.take()
        if chans and (not was_continuous
                      or len(next(iter(chans.values()))) >= self.boards.rate):
            self.process(chans)   # writes the final window's raw fragments
        # raw_paths is populated by process()/save_raw, so read it AFTER
        n_raw = len(self.boards.raw_paths)
        raw = f"{n_raw} raw fragment(s) in raw/" if n_raw else "no raw"
        self.emit("log", text=f"stopped; saved to {self.session_dir}/ ({raw})")

    # ---- spectrum
    def _bins_for(self, x, rate, denoise):
        # optionally visualize what whisper would hear: run the active
        # denoiser (only if already loaded; never trigger a load here)
        if denoise:
            kind = self.cfg["denoise"]
            if kind != "off" and kind in self.denoisers:
                try:
                    x = self.denoisers[kind](normalize(x))
                except Exception:
                    pass
        win = np.hanning(len(x))
        # scale to dBFS: full-scale sine -> 0 dB (hann coherent gain 0.5)
        mag = np.abs(np.fft.rfft(x * win)) / (len(x) / 4)
        freqs = np.fft.rfftfreq(len(x), 1 / rate)
        edges = np.geomspace(50, rate / 2, SPECTRUM_BINS + 1)
        bins = []
        for i in range(SPECTRUM_BINS):
            m = (freqs >= edges[i]) & (freqs < edges[i + 1])
            if m.any():
                v = mag[m].max()
            else:
                # display band narrower than one FFT bin (low end of the
                # log axis at high rates): interpolate, not a black stripe
                v = np.interp(np.sqrt(edges[i] * edges[i + 1]), freqs, mag)
            bins.append(round(20 * np.log10(v + 1e-9), 1))
        return bins

    def _audacity_db(self, x, rate, denoise):
        """Per-FFT-bin dB exactly as Audacity's spectrogram computes it:
        Hann window (2048) scaled by 2/sum(window) so a full-scale sine is
        0 dB, centred in a zero-padded 4096-point FFT, 10*log10(|X|^2),
        floor -160 dB. Bin k is at k * rate / 4096 Hz."""
        if denoise:
            kind = self.cfg["denoise"]
            if kind != "off" and kind in self.denoisers:
                try:
                    x = self.denoisers[kind](normalize(x))
                except Exception:
                    pass
        x = np.asarray(x, np.float64)[-SPECTRUM_N:]
        n = len(x)
        win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)   # Hann
        win *= 2.0 / win.sum()
        fft_len = n * SPECTRUM_PAD
        buf = np.zeros(fft_len)
        pad = (n * (SPECTRUM_PAD - 1)) // 2
        buf[pad:pad + n] = x * win
        power = np.abs(np.fft.rfft(buf)) ** 2
        db = np.full(power.shape, -160.0)
        nz = power > 0
        db[nz] = 10 * np.log10(power[nz])
        return np.round(db, 1).tolist()

    def spectrum_full(self):
        """Audacity-equivalent per-bin dB for every channel (web UI)."""
        with self.boards.lock:
            rate = self.boards.rate
            avail = self.boards.channels_available()
            latest = {c: self.boards.latest[c].copy() for c in avail}
        sel = self.cfg["channel"]
        if sel == "mix":
            listening = list(avail)
        else:
            listening = [int(sel)] if int(sel) in avail else []
        return {"rate": rate, "channels": avail, "listening": listening,
                "fft_len": SPECTRUM_N * SPECTRUM_PAD,
                "db": {c: self._audacity_db(latest[c], rate, c in listening)
                       for c in avail}}

    def spectrum(self):
        """Per-channel log spectra + which channel(s) whisper is listening to
        (the selected channel, or all when 'mix'). The UI draws one row per
        channel and boxes the listened rows; those rows get the denoiser
        preview so they show what whisper actually hears."""
        with self.boards.lock:
            rate = self.boards.rate
            avail = self.boards.channels_available()
            latest = {c: self.boards.latest[c].copy() for c in avail}
        sel = self.cfg["channel"]
        if sel == "mix":
            listening = list(avail)
        else:
            listening = [int(sel)] if int(sel) in avail else []
        return {"rate": rate, "channels": avail, "listening": listening,
                "bins": {c: self._bins_for(latest[c], rate, c in listening)
                         for c in avail}}


ENGINE = Engine()
app = FastAPI()

HTML = """<!doctype html>
<html><head><title>Stanford Robosub Inter Vehicle Communication</title><style>
body{font-family:system-ui;background:#fff;color:#222;margin:0;padding:16px}
h2{margin:0 0 12px;color:#8c1515}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:10px}
select,input,button{background:#f6f6f6;color:#222;border:1px solid #ccc;
  border-radius:6px;padding:6px 10px;font-size:14px}
button{cursor:pointer}
#rec{background:#2c8c2c;color:#fff;min-width:110px}
#rec.on{background:#c33;color:#fff}
#status{color:#567;font-size:13px}
.layout{display:flex;gap:16px;align-items:flex-start}
.left{flex:1;min-width:0}
.right{width:420px;flex-shrink:0}
.modelrow{display:flex;gap:8px;align-items:center;margin-bottom:6px}
.modelrow>label{color:#555;font-size:13px}
.modelrow select{flex:1;min-width:0}
.grid{display:grid;grid-template-columns:auto 1fr;gap:9px 10px;
  align-items:center;margin:10px 0 12px}
.grid>label{text-align:right;color:#555;font-size:13px}
.grid select,.grid input{width:100%;box-sizing:border-box}
.actions{display:flex;gap:8px;margin-bottom:8px}
.actions button{flex:1}
canvas{background:#fafafa;border:1px solid #ddd;border-radius:6px;display:block}
#transcript{background:#f4faf4;border:1px solid #bcd8bc;border-radius:6px;
  padding:14px;min-height:150px;max-height:340px;overflow-y:auto;
  font-size:16px;line-height:1.5;margin-top:10px;white-space:pre-wrap}
#transcript .seg{color:#7a9;font-size:12px;margin-right:8px}
#log{background:#f7f7f7;border:1px solid #ddd;border-radius:6px;padding:10px;
  height:200px;overflow-y:auto;font-family:monospace;font-size:13px;
  white-space:pre-wrap;margin-top:10px;color:#333}
.t{color:#282}.m{color:#679}
</style></head><body>
<h2>Stanford Robosub Inter Vehicle Communication</h2>
<div class=layout>
<div class=left>
<canvas id=spec width=1200 height=520></canvas>
</div>
<div class=right>
<div class=modelrow>
 <label>model</label>
 <select id=model></select>
 <button id=load>load</button>
 <button id=unload>clear</button>
</div>
<div id=mstat class=m>no model loaded</div>
<div class=grid>
 <label>mode</label>
 <select id=mode>
   <option value=manual>manual (start/stop)</option>
   <option value=continuous>continuous (windowed)</option></select>
 <label>window(s)</label>
 <input id=window type=number value=10 min=2 max=60>
 <label>channel</label>
 <select id=channel></select>
 <label>denoise</label>
 <select id=denoise>
   <option>off</option><option>metricgan</option><option>sepformer</option></select>
 <label>rate</label>
 <select id=rate>
   <option>96000</option><option>48000</option><option>32000</option>
   <option>24000</option><option>16000</option></select>
 <label>bits</label>
 <select id=bits>
   <option>16</option><option selected>24</option></select>
 <label>scale</label>
 <select id=sscale>
   <option value=mel selected>mel</option><option value=linear>linear</option>
   <option value=log>logarithmic</option></select>
 <label>min freq (Hz)</label>
 <input id=fmin type=number value=0 min=0 step=100>
 <label>max freq (Hz)</label>
 <input id=fmax type=number value=20000 min=100 step=1000>
 <label>gain (dB)</label>
 <input id=sgain type=number value=20 step=1>
 <label>range (dB)</label>
 <input id=srange type=number value=80 min=1 step=1>
</div>
<div class=actions>
 <button id=rec>● start</button>
 <button id=clear>clear transcription</button>
</div>
<div id=status></div>
<div id=transcript></div>
<div id=log></div>
</div>
</div>
<script>
const $=id=>document.getElementById(id);
let recording=false;
let lastSeq=-1;   // dedupe transcript/log events replayed after a reconnect
async function api(p,body){const r=await fetch(p,{method:'POST',
  headers:{'Content-Type':'application/json'},
  body:JSON.stringify(body||{})});return r.json();}
function cfg(){api('/api/config',{mode:$('mode').value,
  window:parseFloat($('window').value),channel:$('channel').value,
  denoise:$('denoise').value,rate:parseInt($('rate').value),
  bits:parseInt($('bits').value)});}
['mode','window','channel','denoise','rate','bits'].forEach(
  id=>$(id).onchange=cfg);
$('load').onclick=()=>api('/api/load_model',{name:$('model').value});
$('unload').onclick=()=>api('/api/unload_model');
$('rec').onclick=()=>{recording?api('/api/stop'):api('/api/start');};
$('clear').onclick=()=>{$('transcript').innerHTML='';};
function logLine(html){const d=$('log');d.innerHTML+=html+'\\n';
  d.scrollTop=d.scrollHeight;}
const ctx=$('spec').getContext('2d');
// Spectrogram drawn the way Audacity 3.x draws it with its defaults
// (Spectrogram Settings: Mel scale, 0-20000 Hz, gain 20 dB, range 80 dB,
// Hann 2048, zero padding x2, Roseus colours). The server sends Audacity's
// per-bin dB; here each pixel row takes the max over its FFT bins (or the
// interpolated value when the row is narrower than a bin), then
// v=(dB+range+gain)/range, clamped, colour = roseus[int(v*255)].
const ML=60,MT=10,MB=24,MR=64,COLW=8,ROWGAP=16,NROWS=4,RIGHTW=420;
let NYQ=48000,FFTLEN=4096;
const S={scale:'mel',fmin:0,fmax:20000,gain:20,range:80};
const LUT_HEX='01010101020202020202030302030402040502050603060703070803080a03090c030a0e030c10030d11030e13020f1502101702111902121b02131e01142001152201162401172601182800192b001a2d001b2f001b32001c34001d36001e39001e3b011f3e01204001204302214503214804224a05234d06234f0823520924540b24560d25590f255b11255e1325601526631726651926681b266a1d266c1f266f2126712326732626762826782a267a2c267c2e267e3126803326823525843725863a25883c248a3e248b41248d43238f4523904823924a22934c22954f2196512197542098562099581f9a5b1f9b5d1e9c5f1d9d621d9e641c9f671c9f691ba06b1ba06e1aa1701aa17219a17519a27718a27918a27c17a27e17a28017a28316a18516a18716a18916a18c16a08e16a090169f92169f94169e96169d99169d9b179c9d179b9f179aa11899a31898a51997a71a96a91a95ab1b94ad1c93af1d92b11d91b31e90b51f8eb7208db8218cba228bbc2389be2488c02587c12785c32884c52982c62a81c82b80ca2d7ecb2e7dcd2f7bce307ad03278d13377d33475d43674d63772d73971d93a6fda3c6edb3d6ddd3f6bde406adf4268e14367e24565e34664e44863e54961e64b60e74d5ee94e5dea505ceb525bec5359ed5558ed5757ee5956ef5a54f05c53f15e52f26051f26150f3634ff4654ef5674df5694cf66b4bf66c4af76e4af87049f87248f87448f97647f97847fa7a46fa7c46fa7e46fb8046fb8245fb8446fb8646fb8846fc8a46fc8c46fc8e47fc9048fc9248fc9449fc964afb984bfb9a4cfb9c4dfb9e4efba050fba251faa453faa655faa857f9aa58f9ac5af8ae5df8b05ff8b261f7b463f7b666f6b868f6ba6bf5bc6ef4be70f4c073f3c276f3c379f2c57cf2c77ff1c983f0cb86f0cd89efcf8cefd090eed293eed497edd59aedd79eecd9a1ecdaa5ecdca9ecdeacebdfb0ebe1b4ebe2b7ebe4bbebe5bfebe6c2ece8c6ece9c9eceacdedecd0ededd4eeeed7efefdbf0f0def1f2e1f2f3e4f3f4e7f4f5eaf6f6edf7f7f0f9f8f2fbf9f5fdfaf7fefbf9';
const LUT=[];for(let i=0;i<256;i++)LUT.push([
  parseInt(LUT_HEX.substr(i*6,2),16),parseInt(LUT_HEX.substr(i*6+2,2),16),
  parseInt(LUT_HEX.substr(i*6+4,2),16)]);
const specEl=$('spec');
// fill the left column; crisp (backing store == on-screen pixels), rows
// sized so the four spectrograms span the viewport height
specEl.width=Math.max(560,window.innerWidth-RIGHTW-48);
const availH=Math.max(360,
  window.innerHeight-specEl.getBoundingClientRect().top-16);
const ROWH=Math.max(70,
  Math.floor((availH-MT-MB-(NROWS-1)*ROWGAP)/NROWS));
specEl.height=MT+NROWS*ROWH+(NROWS-1)*ROWGAP+MB;
const PW=specEl.width-ML-MR,CW=specEl.width,CH=specEl.height;
const rowY=i=>MT+i*(ROWH+ROWGAP);
let _rt;window.addEventListener('resize',()=>{
  clearTimeout(_rt);_rt=setTimeout(()=>location.reload(),400);});
const BG=`rgb(${LUT[0][0]},${LUT[0][1]},${LUT[0][2]})`;
const plots=[],pctxs=[];
function clearPlots(){for(let i=0;i<NROWS;i++){
  pctxs[i].fillStyle=BG;pctxs[i].fillRect(0,0,PW,ROWH);}}
for(let i=0;i<NROWS;i++){const p=document.createElement('canvas');
  p.width=PW;p.height=ROWH;plots.push(p);pctxs.push(p.getContext('2d'));}
clearPlots();
// frequency scale (Audacity NumberScale): fraction 0..1 bottom->top <-> Hz
const mel=f=>2595*Math.log10(1+f/700),imel=m=>700*(Math.pow(10,m/2595)-1);
function fmaxEff(){return Math.min(S.fmax,NYQ);}
function fminEff(){const lo=Math.max(0,Math.min(S.fmin,fmaxEff()-1));
  return S.scale==='log'?Math.max(lo,1):lo;}
function frac2f(t){const lo=fminEff(),hi=fmaxEff();
  if(S.scale==='mel')return imel(mel(lo)+t*(mel(hi)-mel(lo)));
  if(S.scale==='log')return lo*Math.pow(hi/lo,t);
  return lo+t*(hi-lo);}
function f2frac(f){const lo=fminEff(),hi=fmaxEff();
  if(S.scale==='mel')return (mel(f)-mel(lo))/(mel(hi)-mel(lo));
  if(S.scale==='log')return Math.log(f/lo)/Math.log(hi/lo);
  return (f-lo)/(hi-lo);}
// per pixel row (top row first): FFT-bin span [b0,b1)
let ROWBINS=null;
function buildRows(){const binHz=2*NYQ/FFTLEN;ROWBINS=[];
  for(let y=0;y<ROWH;y++){const t1=1-y/ROWH,t0=1-(y+1)/ROWH;
    ROWBINS.push([frac2f(t0)/binHz,frac2f(t1)/binHz]);}}
buildRows();
function rowValue(db,b0,b1){const n=db.length;
  const i0=Math.floor(b0),i1=Math.floor(b1);
  if(i1>i0){let v=-1e9;for(let k=i0;k<i1&&k<n;k++)if(db[k]>v)v=db[k];
    return v;}
  const k=Math.min(n-2,i0),x=b0-i0;return db[k]*(1-x)+db[k+1]*x;}
let colCv=null,colCtx=null,colImg=null;
// push one new time-column into channel i's scrolling strip
function pushColumn(i,db){
  if(!colCv){colCv=document.createElement('canvas');colCv.width=1;
    colCv.height=ROWH;colCtx=colCv.getContext('2d');
    colImg=colCtx.createImageData(1,ROWH);}
  for(let y=0;y<ROWH;y++){const r=ROWBINS[y];
    let v=(rowValue(db,r[0],r[1])+S.range+S.gain)/S.range;
    v=Math.min(1,Math.max(0,v));const c=LUT[Math.floor(v*255)],o=y*4;
    colImg.data[o]=c[0];colImg.data[o+1]=c[1];colImg.data[o+2]=c[2];
    colImg.data[o+3]=255;}
  colCtx.putImageData(colImg,0,0);
  const pc=pctxs[i];pc.drawImage(plots[i],-COLW,0);
  pc.imageSmoothingEnabled=false;
  pc.drawImage(colCv,PW-COLW,0,COLW,ROWH);}
function freqTicks(){const lo=fminEff(),hi=fmaxEff(),out=[];
  [0,100,200,500,1000,2000,3000,5000,8000,10000,15000,20000,25000,30000,
   40000,48000].forEach(f=>{if(f>=lo&&f<=hi&&!(S.scale==='log'&&f<=0))
     out.push(f);});
  return out;}
let lastMsg=null;
function render(msg){lastMsg=msg||lastMsg;
  const have=(lastMsg&&lastMsg.db)||{},listen=(lastMsg&&lastMsg.listening)||[];
  ctx.fillStyle='#fafafa';ctx.fillRect(0,0,CW,CH);
  const ticks=freqTicks();
  for(let i=0;i<NROWS;i++){const y0=rowY(i);
    if(have[i]!==undefined)ctx.drawImage(plots[i],ML,y0);
    else{ctx.fillStyle='#ededed';ctx.fillRect(ML,y0,PW,ROWH);
      ctx.fillStyle='#b0b0b0';ctx.font='12px system-ui';ctx.textAlign='center';
      ctx.fillText('no board',ML+PW/2,y0+ROWH/2+4);}
    ctx.font='10px system-ui';ctx.fillStyle='#888';ctx.textAlign='right';
    let lastY=1e9;
    ticks.forEach(f=>{const y=y0+ROWH*(1-f2frac(f));
      if(lastY-y<11)return;lastY=y;
      ctx.fillText(f>=1000?(f/1000)+'k':f,ML-5,y+3);});
    const boxed=listen.indexOf(i)>=0;
    ctx.textAlign='left';
    ctx.font=boxed?'bold 13px system-ui':'12px system-ui';
    ctx.fillStyle=boxed?'#8c1515':'#555';
    ctx.fillText('ch'+i,4,y0+15);
    if(boxed){ctx.strokeStyle='#8c1515';ctx.lineWidth=3;
      ctx.strokeRect(ML-2,y0-2,PW+4,ROWH+4);}}
  ctx.fillStyle='#666';ctx.font='11px system-ui';ctx.textAlign='center';
  ctx.fillText('time →',ML+PW/2,CH-7);
  // shared dB colorbar: -(gain+range) .. -gain dBFS
  const bx=CW-MR+18,bw=14,cbH=CH-MT-MB,hi=-S.gain,lo=-S.gain-S.range;
  for(let y=0;y<cbH;y++){const c=LUT[Math.floor((1-y/cbH)*255)];
    ctx.fillStyle=`rgb(${c[0]},${c[1]},${c[2]})`;ctx.fillRect(bx,MT+y,bw,1);}
  ctx.fillStyle='#666';ctx.textAlign='left';ctx.font='11px system-ui';
  for(let k=0;k<=4;k++){const db=hi-k*(hi-lo)/4,y=MT+cbH*k/4;
    ctx.fillText(Math.round(db),bx+bw+3,y+4);}
  ctx.fillText('dB',bx+bw+3,MT+cbH+14);}
function specCfg(){const g=parseFloat($('sgain').value),
  r=parseFloat($('srange').value),lo=parseFloat($('fmin').value),
  hi=parseFloat($('fmax').value);
  S.scale=$('sscale').value;
  if(isFinite(g))S.gain=g;if(isFinite(r)&&r>0)S.range=r;
  if(isFinite(lo)&&lo>=0)S.fmin=lo;if(isFinite(hi)&&hi>0)S.fmax=hi;
  buildRows();clearPlots();render(null);}
['sscale','fmin','fmax','sgain','srange'].forEach(id=>$(id).onchange=specCfg);
function drawSpec(msg){const db=msg.db||{};
  if(msg.fft_len&&(msg.fft_len!==FFTLEN||msg.rate/2!==NYQ)){
    FFTLEN=msg.fft_len;NYQ=msg.rate/2;buildRows();clearPlots();}
  for(let i=0;i<NROWS;i++)if(db[i]!==undefined)pushColumn(i,db[i]);
  render(msg);}
render(null);
function connect(){const ws=new WebSocket(`ws://${location.host}/ws`);
 ws.onmessage=e=>{const m=JSON.parse(e.data);
  // transcript/log carry _seq; skip ones already shown (replay after reconnect)
  if(m._seq!==undefined){if(m._seq<=lastSeq)return;lastSeq=m._seq;}
  if(m.type==='spectrum')drawSpec(m);
  else if(m.type==='transcript'){
    const tr=$('transcript');
    tr.innerHTML+=`<div><span class=seg>#${m.n}</span>${m.text||'&mdash;'}</div>`;
    tr.scrollTop=tr.scrollHeight;
    logLine(`<span class=t>[${m.name}.wav ${m.secs}s asr=${m.asr}s]</span> ${m.text}`);}
  else if(m.type==='log')logLine(`<span class=m># ${m.text}</span>`);
  else if(m.type==='status'){recording=m.recording;
    $('rec').textContent=recording?'■ stop':'● start';
    $('rec').className=recording?'on':'';
    $('mstat').textContent=m.model?`model: ${m.model}`:'no model loaded';
    $('status').textContent=(m.busy?m.busy+' ':'')+
      (recording?`recording ${m.recorded}s | `:'')+
      `${m.rate/1000} kHz / ${m.bits}-bit`+
      (m.dropped?` | dropped ${m.dropped}`:'')+
      (m.channels.length?'':' | NO BOARDS');}};
 ws.onclose=()=>setTimeout(connect,1500);}
fetch('/api/init').then(r=>r.json()).then(d=>{
  d.models.forEach(m=>{const o=document.createElement('option');
    o.textContent=m;if(m===d.default)o.selected=true;
    $('model').appendChild(o);});
  d.channels.concat(['mix']).forEach(c=>{const o=document.createElement('option');
    o.textContent=c;$('channel').appendChild(o);});
  connect();});
</script></body></html>"""


@app.get("/")
def index():
    return HTMLResponse(HTML)


@app.post("/api/init")
@app.get("/api/init")
def init():
    return {"models": whisper.available_models(),
            "default": "large-v3",
            "channels": ENGINE.boards.channels_available()}


@app.post("/api/config")
async def config(body: dict):
    ENGINE.cfg.update({k: v for k, v in body.items()
                       if k in ("channel", "denoise", "mode", "window")})
    # rate/bits go straight to the boards (frozen while recording so the
    # raw WAV headers stay truthful)
    rate, bits = body.get("rate"), body.get("bits")
    if rate is not None or bits is not None:
        if ENGINE.boards.recording:
            ENGINE.emit("log", text="stop recording to change rate/bits")
        else:
            want_rate = None if rate == ENGINE.boards.rate else rate
            want_bits = None if bits == ENGINE.boards.bits else bits
            if want_rate or want_bits:
                try:
                    ENGINE.boards.configure(rate=want_rate, bits=want_bits)
                    ENGINE.emit("log", text=f"boards -> rate={rate} bits={bits}")
                except ValueError as e:
                    ENGINE.emit("log", text=f"bad rate/bits: {e}")
    ENGINE.emit("log", text=f"config: {ENGINE.cfg}")
    # preload the denoiser so the spectrogram can show enhanced audio
    kind = ENGINE.cfg["denoise"]
    if kind != "off" and kind not in ENGINE.denoisers:
        threading.Thread(target=ENGINE.get_denoiser, args=(kind,),
                         daemon=True).start()
    return {"ok": True}


@app.post("/api/load_model")
async def load_model(body: dict):
    threading.Thread(target=ENGINE.load_model, args=(body["name"],),
                     daemon=True).start()
    return {"ok": True}


@app.post("/api/unload_model")
async def unload_model():
    threading.Thread(target=ENGINE.unload_model, daemon=True).start()
    return {"ok": True}


@app.post("/api/start")
async def start():
    threading.Thread(target=ENGINE.start, daemon=True).start()
    return {"ok": True}


@app.post("/api/stop")
async def stop():
    threading.Thread(target=ENGINE.stop, daemon=True).start()
    return {"ok": True}


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    import asyncio
    try:
        cursor = 0                         # replay retained history on connect
        while True:
            evs, cursor = ENGINE.events_since(cursor)
            for ev in evs:
                await sock.send_text(json.dumps(ev))
            spec = await asyncio.to_thread(ENGINE.spectrum_full)
            await sock.send_text(json.dumps({"type": "spectrum", **spec}))
            await sock.send_text(json.dumps(
                {"type": "status",
                 "recording": ENGINE.boards.recording,
                 "model": ENGINE.model_name,
                 "busy": ENGINE.busy,
                 "recorded": round(ENGINE.boards.recorded_seconds(), 1),
                 "dropped": ENGINE.boards.stats["dropped"],
                 "rate": ENGINE.boards.rate,
                 "bits": ENGINE.boards.bits,
                 "channels": ENGINE.boards.channels_available()}))
            await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass


# --------------------------------------------------------------- terminal CLI
BLOCKS = " ▁▂▃▄▅▆▇█"


def _spark(bins, n, lo, hi):
    """Downsample a per-channel dB spectrum to n block chars (log-freq axis)."""
    step = len(bins) / n
    span = (hi - lo) or 1.0
    out = []
    for i in range(n):
        seg = bins[int(i * step):int((i + 1) * step)] or [lo]
        f = (max(seg) - lo) / span
        out.append(BLOCKS[max(0, min(8, int(f * 8)))])
    return "".join(out)


def _print_events(eng, cursor):
    """Format and print new transcript / log events; return the next cursor."""
    evs, cursor = eng.events_since(cursor)
    for ev in evs:
        t = time.strftime("%H:%M:%S")
        if ev["type"] == "transcript":
            print(f"[{t}] #{ev['n']} {ev['name']}  ({ev['secs']}s, "
                  f"asr {ev['asr']}s)  {ev['text'] or '—'}", flush=True)
        elif ev["type"] == "log":
            print(f"[{t}] {ev['text']}", flush=True)
    return cursor


def _print_status(eng, lo, hi):
    """One-line per-channel spectrum sparkline + recorded time / drops."""
    spec = eng.spectrum()
    if not spec["channels"]:
        return
    cells = []
    for ch in spec["channels"]:
        mark = "*" if ch in spec["listening"] else " "
        cells.append(f"ch{ch}{mark}{_spark(spec['bins'][ch], 12, lo, hi)}")
    rec = eng.boards.recorded_seconds()
    drp = eng.boards.stats["dropped"]
    print(f"[{time.strftime('%H:%M:%S')}] {rec:6.1f}s drop={drp:<4d} "
          + "  ".join(cells), flush=True)


def run_cli(args):
    """Purely terminal front-end: same capability as the web UI, print-driven.
    The '*' after a channel marks the one(s) whisper is listening to; the
    sparkline is that channel's log-frequency spectrum (pinger band visible).
    With --no-model it records raw audio only (no whisper, no transcription)."""
    eng = ENGINE
    eng.echo = False                      # we format the events ourselves
    boards = eng.boards
    if not boards.connected:
        sys.exit("no Daisy boards connected")
    print(f"boards: {boards.connected}")

    if args.rate or args.bits:
        boards.configure(rate=args.rate, bits=args.bits)
        time.sleep(0.4)                   # let the new-format frames arrive

    eng.cfg.update(mode="continuous" if args.continuous else "manual",
                   window=args.window, channel=args.channel,
                   denoise=args.denoise)

    cursor = 0
    if args.no_model:
        print("no model -- recording raw audio only (no transcription)",
              flush=True)
    else:
        print(f"loading model {args.model} ...", flush=True)
        eng.load_model(args.model)
        cursor = _print_events(eng, cursor)
        if eng.model is None:
            sys.exit("model failed to load")
        if args.denoise != "off":
            print(f"loading denoiser {args.denoise} ...", flush=True)
            eng.get_denoiser(args.denoise)

    eng.start()
    mode = eng.cfg["mode"]
    if args.no_model:
        tail = ("windows record live; Ctrl-C to stop" if mode == "continuous"
                else "Ctrl-C to stop & save the take")
        proc = "record-only"
    else:
        tail = ("windows transcribe live; Ctrl-C to stop"
                if mode == "continuous"
                else "Ctrl-C to stop & transcribe the take")
        proc = f"denoise={args.denoise}"
    print(f"recording ({mode}, ch={args.channel}, "
          f"{boards.rate} Hz/{boards.bits}-bit, {proc}) "
          f"-> {eng.session_dir}/ -- {tail}", flush=True)

    last = 0.0
    try:
        while True:
            cursor = _print_events(eng, cursor)
            now = time.time()
            if now - last >= args.status_every:
                _print_status(eng, args.min_db, args.max_db)
                last = now
            time.sleep(0.15)
    except KeyboardInterrupt:
        print("\nstopping ...", flush=True)
        eng.stop()
        _print_events(eng, cursor)
        eng.boards.shutting_down = True   # quiet the readers as we exit


def parse_args():
    p = argparse.ArgumentParser(
        description="Terminal CLI (default) for live Whisper transcription of "
                    "the Daisy hydrophone streams; --web runs the browser UI.")
    p.add_argument("--web", action="store_true",
                   help="serve the web UI instead of running in the terminal")
    p.add_argument("--port", type=int, default=7860, help="web UI port")
    p.add_argument("--model", default="large-v3", help="whisper model name")
    p.add_argument("--no-model", action="store_true",
                   help="skip whisper; record raw audio only (no transcription)")
    p.add_argument("--channel", default="0",
                   choices=["0", "1", "2", "3", "mix"],
                   help="hydrophone to transcribe (or 'mix')")
    p.add_argument("--denoise", default="off",
                   choices=["off", "metricgan", "sepformer"])
    p.add_argument("--continuous", action="store_true",
                   help="transcribe fixed windows live (else one take on stop)")
    p.add_argument("--window", type=float, default=10.0,
                   help="continuous window length in seconds (default 10)")
    p.add_argument("--rate", type=int, default=None,
                   choices=[96000, 48000, 32000, 24000, 16000],
                   help="set board sample rate (default: leave as-is)")
    p.add_argument("--bits", type=int, default=None, choices=[16, 24],
                   help="set board bit depth (default: leave as-is)")
    p.add_argument("--min-db", type=float, default=-100.0,
                   help="level-meter floor (default -100)")
    p.add_argument("--max-db", type=float, default=-60.0,
                   help="level-meter ceiling (default -60)")
    p.add_argument("--status-every", type=float, default=2.0,
                   help="seconds between level-meter status lines (default 2)")
    return p.parse_args()


def _lan_ip():
    """Best-effort primary LAN IP (the default-route interface's address)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))     # no packets sent; just picks the iface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA not available"
    _args = parse_args()
    if _args.web:
        url = f"http://{_lan_ip()}:{_args.port}/"
        print(f"\n    open in your browser:  {url}\n", flush=True)
        print(f"boards: {ENGINE.boards.connected}")
        uvicorn.run(app, host="0.0.0.0", port=_args.port, log_level="warning")
    else:
        run_cli(_args)