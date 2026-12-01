# Pool recording: start here

This folder says **what to play into the pool, what to record, and in what order** for the
underwater speech session (session 2). Everything here points into
[`../uw_speech_enhancement/`](../uw_speech_enhancement/), which holds the code. The full
procedure is the checklist,
[`../uw_speech_enhancement/docs/RECORDING_SESSION_CHECKLIST.md`](../uw_speech_enhancement/docs/RECORDING_SESSION_CHECKLIST.md),
and the protocol is [`../uw_speech_enhancement/PROTOCOL.md`](../uw_speech_enhancement/PROTOCOL.md).
This page is the short version.

- **Play:** six WAV files (speech, sweeps, a level tone) through the Lubell LL916C. See
  [`AUDIO_FILES.md`](AUDIO_FILES.md). They are not in git (354 MB); build them with
  [`get_audio.ps1`](get_audio.ps1).
- **Record:** the four hydrophones on the two Daisy Seed boards (96 kHz, 24-bit), on the Linux
  capture machine.
- **Time:** about 1 h 50 min of playback in 18 takes, about 3.5 to 4 h with setup and moves.

## 1. The chain

```
PLAYBACK (Windows PC)
  PC --USB-C--> UGREEN USB-C DAC --3.5 mm to RCA--> Fosi M03 amp (AUDIO IN, switch on PBTL)
  Fosi SPK OUT + / - (banana) --> banana-to-1/4" adapter --> 1/4" cable --> AC205C box
  AC205C --3-pin Conxall--> LL916C projector (50 ft cable), at least 1 m deep

RECORDING (Linux laptop or Orin)
  4 hydrophones --> preamps --> Daisy A (hyd 0, 1) and Daisy B (hyd 2, 3) --USB--> Linux
```

- **The amplifier is bridged.** Connect only SPK OUT + and - to the AC205C. Never tie either
  terminal to any ground. Measure with a battery multimeter across those two terminals.
- Amp and power brick on a GFCI outlet (press TEST first), on dry ground away from the water.
- **Nobody in the water while the projector plays.**
- Do not drive the projector in air.

## 2. What to play and record, in order

Each take records the hydrophones for the take's length plus about 30 s of margin. "Play" is the
file the PC sends to the projector; "nothing" means the projector is silent and you record the
pool as it is. Distances are projector to hydrophone, at the same depth, on the projector's axis.

| # | Take id | Distance | Play | Length | What it is for |
|---|---|---|---|---|---|
| 0 | `dryrun` | bucket | `anchor.wav` | 1.2 min | Desk test of the whole chain, projector in a bucket of water. Must print `dry run: PASS`. Not scored. |
| 1 | `ref_sweeps` | 1 m | `sweeps.wav` | 1.0 min | Chain reference: measures the projector + water + hydrophone response close up. |
| 2 | `ref_speech` | 1 m | `pilot.wav` | 2.7 min | Chain reference speech (20 sentences). |
| 3 | `pilot_speech` | 3 m | `pilot.wav` | 2.7 min | **Pilot.** Score it with plain Whisper (C0) right away: see section 4. |
| 4 | `p1_noise` | 1 m | nothing | 1.0 min | Pool background noise at 1 m. |
| 5 | `p1_sweeps` | 1 m | `sweeps.wav` | 1.0 min | Channel at 1 m. |
| 6 | `p1_speech` | 1 m | `speech.wav` | 27.5 min | **Main test set:** 200 sentences. |
| 7 | `p1_anchor` | 1 m | `anchor.wav` | 1.2 min | First block again, checks recorder drift. |
| 8 | `p3_noise` | 3 m | nothing | 1.0 min | Background noise at 3 m. |
| 9 | `p3_sweeps` | 3 m | `sweeps.wav` | 1.0 min | Channel at 3 m. |
| 10 | `p3_speech` | 3 m | `speech.wav` | 27.5 min | Main test set at 3 m. |
| 11 | `p3_anchor` | 3 m | `anchor.wav` | 1.2 min | Drift check. |
| 12 | `p6_noise` | 6 m | nothing | 1.0 min | Background noise at 6 m. |
| 13 | `p6_sweeps` | 6 m | `sweeps.wav` | 1.0 min | Channel at 6 m. |
| 14 | `p6_speech` | 6 m | `speech.wav` | 27.5 min | Main test set at 6 m. |
| 15 | `p6_anchor` | 6 m | `anchor.wav` | 1.2 min | Drift check. |
| 16 | `p3bub_noise` | 3 m | nothing, **air stone on** | 2.0 min | Bubble noise only. |
| 17 | `p3bub_speech` | 3 m | `bubble.wav`, **air stone on** | 9.5 min | Speech in real bubble noise (68 sentences). |

The level tone `tone_1k.wav` is played once before take 1, only to set the amp knob.
The distances depend on the pool. If it is too small for 6 m, plan with other `--distances`.
No air pump: plan with `--no-bubbles` and skip takes 16 and 17.

## 3. The day, step by step

Run these from `research/uw_speech_enhancement` in the `uwse` conda environment. Replace
`<date>` with the day, for example `2026-12-06`.

**At the desk, before the day**

1. Build and check the audio: `powershell -File ..\POOL_RECORDING_START_HERE\get_audio.ps1`.
2. Find the USB DAC's device number:
   `python -c "import sounddevice as sd; print(sd.query_devices())"`. Use it as `--device`.
3. Write the session plan (fill in the pool size):
   ```
   python scripts/run_session.py plan --bench data/bench/v1 --session 2 --channel-map configs/session_channels_v1.json --session-dir sessions/<date>_s2 --distances 1 3 6 --pool-length-m L --pool-width-m W --pool-depth-m D --date <date>
   ```
   This writes `sessions/<date>_s2/RUN_SHEET.md`. **Print it** and log every take on it.
4. Expected level: `python scripts/run_session.py levels --session-dir sessions/<date>_s2 --target-sl-db 157.5 --brick-v 32`.
   It prints the tone voltage to set, about 1.5 Vrms on the meter at the amp.
5. Bucket dry run (take 0).

**At the pool, once**

6. Power up with the amp knob at minimum. Play the tone:
   `python scripts/run_session.py tone --session-dir sessions/<date>_s2 --device <N>`.
   Raise the knob until the meter reads the printed voltage. **Tape the knob.**
7. Check it: `python scripts/run_session.py levels --session-dir sessions/<date>_s2 --tone-vrms <reading> --brick-v 32`.
   No warnings means go.

**Every take, in the order of the table**

8. On the PC, print the record commands:
   `python scripts/run_session.py daisy-cmds --session-dir sessions/<date>_s2 --take-id <take>`.
   Type the printed `record_daisy.py` lines on the Linux machine (they are also in `RUN_SHEET.md`).
9. Within 20 s, on the PC: `python scripts/run_session.py take --session-dir sessions/<date>_s2 --take-id <take> --device <N> --distance-m <d> --amp-vrms <reading> --brick-v 32`.
10. Copy the Daisy files to `sessions/<date>_s2/raw/daisyA/` and `raw/daisyB/`.
11. `python scripts/run_session.py verify --session-dir sessions/<date>_s2 --take-id <take>`, then
    `python scripts/run_session.py check --session-dir sessions/<date>_s2 --take-id <take> --run-import`.
    A failed take is redone with `--attempt 2` on both `daisy-cmds` and `take`.

## 4. The pilot decision (after take 3)

Score the pilot with plain Whisper (`check --run-import` on `pilot_speech` already imported it):
```
python scripts/make_score_manifest.py --align data/real/v1_s2/pilot/align.jsonl --bench data/bench/v1 --out data/real/v1_s2/pilot/score
python scripts/pilot_wer.py --manifest data/real/v1_s2/pilot/score/manifest.jsonl --out data/real/v1_s2/pilot/pilot_wer.json --device cuda
```
- **WER of 10 % or more:** the quiet recordings are hard enough; they are the primary comparison.
- **Under 10 %:** the primary comparison becomes the quiet recordings with real pool noise mixed
  in at 0 dB SNR. Nothing changes at the pool: keep recording every take.

## 5. After the session

Keep the whole `sessions/<date>_s2/` folder and `data/real/v1_s2/`. Scoring
(`scripts/score_session.py`, `scripts/mix_real_noise.py`) and the paper numbers
(`scripts/make_paper_numbers.py`) run from those; see
[`../uw_speech_enhancement/README.md`](../uw_speech_enhancement/README.md).
