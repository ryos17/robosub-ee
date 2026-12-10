# Underwater thruster denoising

**Status (2026-12-09):** first pool session recorded. Clean, L1 and L2 takes
are good; L3 was lost to a sub reboot and will not be re-recorded, so the
dataset has two noise levels. The keyboard-driven take is not recorded.

Speech played through an underwater speaker, recorded on the sub's four
hydrophones while the sub's own thrusters run at fixed levels. The goal is a
paired dataset — the same 9.5 minutes of speech, clean and under thruster noise
at several known SNRs — for training and testing denoisers against the noise
the vehicle really makes. This replaces the bubble/distance protocol in
[`../uw_speech_enhancement/POOL_RECORDING/`](../uw_speech_enhancement/POOL_RECORDING/)
as the focus of the pool work.

## Setup

- **Speaker:** caged LL916C on the pool floor, along the wall, at max volume.
- **Recorder:** the sub's four hydrophones on the two Daisy Seed boards
  (`stream_audio.cpp`, 96 kHz / 24-bit), recorded with the
  [`whisper_ivc`](../whisper_ivc/) web UI (`stream_transcribe.py --web`,
  manual Start/Stop). Each take is `data/<session>/raw/ch0..ch3/0.wav` on the
  Orin.
- **Thrusters:** the four vertical thrusters (4–7) driven "up" by pasting an
  8-PWM line into the Teensy's serial port; the four horizontal ones sit at
  1496. Lines are below.

### Input gain fix (prerequisite)

The streaming firmware used to apply a fixed ×100 (+40 dB) digital gain before
the PCM clamp, so thruster noise clipped badly (up to 23% of samples on ch1).
The firmware now boots at gain 1.0 (0 dB) and takes a runtime `gain <x>`
command; see [`gen2/daisyseed_firmware/`](../../gen2/daisyseed_firmware/). At
24-bit this costs nothing: the in-band noise floor with the thrusters off is
about −98 dBFS, and none of the takes below clipped.

## The speech file

`speech_10min.wav` (48 kHz / 24-bit, 9.49 min) is a byte-exact copy of the v1
bench's `session/bubble.wav`: 68 LibriSpeech test-clean sentences in 8 blocks,
with an alignment chirp at each block edge and 3.25 s of silence at the end
for the room to decay. Build it after the v1 bench exists:

```sh
python research/uw_speech_enhancement/get_audio.py        # if data/bench/v1 is missing
python research/uw_thruster_denoising/scripts/make_speech_10min.py
python research/uw_thruster_denoising/scripts/verify_transcript.py
```

This writes `uw_speech_enhancement/data/bench/thruster/` (git-ignored):
`speech_10min.wav`, `speech_10min.json` (sentence times, transcripts and chirp
times) and `speech_10min_transcript.tsv`. The verifier checks every transcript
against LibriSpeech's `.trans.txt` (68/68 match) and every sentence's timing
against the source audio (correlation ≥ 0.998, offset ≤ 2 samples).

## Thruster levels

SNR here means the active-speech level of the clean take over the thruster
noise level, both in the 300 Hz–8 kHz band, averaged over the four channels.
The per-channel spread is large (ch1/ch3 hear the thrusters up to ~14 dB more
than ch0/ch2), so every take is labelled with its measured SNR.

Calibration with short (~6 s) thruster runs at max speaker volume:

| Vertical PWM | Mean SNR |
|---|---|
| 1431 | +7.8 dB |
| 1420 | +0.4 dB |
| 1404 | −2.3 dB |
| 1367 | +0.1 dB |
| 1313 | −5.6 dB |
| 1272 | −10.7 dB |

Noise does not rise smoothly with PWM: 1431 → 1420 jumps about 8 dB, and
1420, 1404 and 1367 all land within 2 dB of each other. Use the levels below
rather than interpolating.

Lines to paste (the last one stops all thrusters; the Teensy holds the last
line it got, there is no watchdog):

```
1496 1496 1496 1496 1367 1367 1367 1367
1496 1496 1496 1496 1313 1313 1313 1313
1496 1496 1496 1496 1272 1272 1272 1272
1500 1500 1500 1500 1500 1500 1500 1500
```

[`scripts/thruster_hold.py`](scripts/thruster_hold.py) does the same from a
script: it holds a level for N minutes, re-sending once a second, and always
sends the stop line on exit, Ctrl-C or hang-up.

## Session 1 (sub clock 2026-11-17)

| Take | Session | Vertical PWM | Mean SNR | Notes |
|---|---|---|---|---|
| clean | `2026_1117_001004` | — | ≈ +40 dB over the floor | speech starts 3.77 s in |
| L1 | `2026_1117_002518` | 1367 | −1.8 dB | starts 8.17 s in |
| L2 | `2026_1117_003538` | 1313 | −7.4 dB | starts 19.07 s in |
| L3 | `2026_1117_004636` | 1272 | — | **lost**, not re-recorded |

All three good takes are complete and unclipped; thruster noise held within
±0.5 dB over each 9-minute take. Every level landed about 2 dB below its
calibration value because the speech in this session's clean take was quieter
than in the calibration take (ch0 −63.8 vs −55.3 dBFS).

**L3 was lost.** The web UI holds a take in memory and writes it only when Stop
is pressed. The sub lost power (most likely a brownout after ~30 minutes of
thruster runs) within seconds of Stop, before the kernel flushed the files, so
all four are 0 bytes. Nothing is recoverable: the swap is zram and the data
blocks were never allocated. L3 was dropped rather than re-recorded. Check the
battery before any future long thruster takes.

## Measuring a take

Run on the Orin from `research/whisper_ivc/data/` (copy the scripts and the
source files to `/tmp` first):

```sh
# 1. source envelope, once, on the laptop
python scripts/env_align.py make speech_10min.wav src_env.npy
# 2. where the speech starts in each take (robust to thruster noise)
python env_align.py src_env.npy 2026_1117_001004 2026_1117_002518
# 3. SNR against the clean take, with the offsets from step 2
python snr_take.py 2026_1117_001004 2026_1117_002518 src_head30.wav speech_10min.json 3.77 8.17
```

`src_head30.wav` is the first 30 s of `speech_10min.wav`. Always pass the
offsets: the plain cross-correlation `snr_take.py` falls back on picks the wrong
start under heavy thruster noise (it put L2 at 35.4 s instead of 19.1 s).

Other scripts in [`scripts/`](scripts/): `clip_check.py` (peak, RMS, samples at
full scale, flat-top runs), `clip_timeline.py` (clipping and RMS per second),
`band_energy.py` (where the noise energy sits), `snr_levels.py` (the short
calibration runs above).

## Keyboard-driven take (not recorded)

The RoboSub repo's teleop drives the sub from the laptop keyboard through a
NATS broker. [`teleop/teleop_up.sh`](teleop/teleop_up.sh) starts the sub side
(NATS, `ros2 launch main hardware.py`, `ros2 run manual keyboard`) in tmux
session `cpu_robosub_teleop`; `teleop_up.sh down` stops it and sends neutral
PWM. [`teleop/keyboard_teleop.sh`](teleop/keyboard_teleop.sh) is the laptop
side: it forwards port 4222 over SSH and runs the RoboSub repo's
`manual/keyboard_local.py` from a RoboSub checkout (`ROBOSUB_DIR`, default
`~/Documents/repos/RoboSub`; needs `nats-py`, `dataclasses-json` and `pynput`,
and macOS Input Monitoring permission for the terminal).

While teleop runs, the arduino node owns the Teensy and overrides pasted PWM
lines, so do the fixed-level takes first. Close any other serial monitor on the
Teensy before starting. Teleop force is capped at 1.0 (default 0.5), well below
the fixed levels, so expect a high SNR.
