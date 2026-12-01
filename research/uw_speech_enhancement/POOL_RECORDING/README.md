# Pool recording: start here

This folder explains the underwater speech recording session (session 2) from end to end: what
the experiment is, what the six audio files contain, what gets recorded, how the equipment is
wired, the exact commands for the day on macOS, Linux and Windows, and what happens to the
recordings afterwards.

- [`README.md`](README.md) (this page): the whole process, in depth.
- [`AUDIO_FILES.md`](AUDIO_FILES.md): the six playback files, their SHA-256 hashes and how to get them.
- [`../docs/RECORDING_SESSION_CHECKLIST.md`](../docs/RECORDING_SESSION_CHECKLIST.md): the operator
  checklist with every flag. Print it with the run sheet.
- [`../PROTOCOL.md`](../PROTOCOL.md): what is frozen and how the results are scored. The binding
  text is the 2026-11-19 amendment at the end of
  [`../docs/RESULTS_E7_SIM_DRYRUN.md`](../docs/RESULTS_E7_SIM_DRYRUN.md).

All paths are relative to the project folder `research/uw_speech_enhancement/` (the parent of this
folder), and every command is run from there.

**In short:** the PC plays six WAV files (speech, sine sweeps, a level tone) through an amplifier
into a Lubell LL916C underwater projector. Four hydrophones, read by two Daisy Seed boards at
96 kHz / 24-bit, record the pool on a separate capture machine. There are 18 takes: about
1 h 50 min of playback, and about 3.5 to 4 h with setup and moves.

## Contents

1. [The experiment and why each take exists](#1-the-experiment-and-why-each-take-exists)
2. [The six audio files: content and how they are built](#2-the-six-audio-files-content-and-how-they-are-built)
3. [What is recorded](#3-what-is-recorded)
4. [The chain and safety](#4-the-chain-and-safety)
5. [The day, step by step](#5-the-day-step-by-step)
6. [After the session: from recordings to the abstract](#6-after-the-session-from-recordings-to-the-abstract)

## 1. The experiment and why each take exists

### The question

The project trains two kinds of system on a simulator of underwater speech (`uwsim`) and asks
which one transfers to real water:

- **Recognizer adaptation (C8):** Whisper large-v3 with a LoRA adapter trained only on simulated
  underwater speech.
- **Speech enhancement (C1, C2, C10):** an enhancement front end before the unadapted recognizer.

The baseline is the unadapted recognizer, **C0** (plain Whisper large-v3). The primary endpoint
is the corpus word error rate (WER) of C8 against C0 on real projector-to-hydrophone speech,
with a paired confidence interval. The simulation work is finished and the C8 checkpoint is
frozen. This session produces the real recordings that the frozen protocol scores. Nothing in
the scoring may be changed after the first take is scored.

The speech is played from a loudspeaker under water (the projector) rather than spoken by a
diver. That gives known reference audio and a known transcript for every utterance, the same
sentences at every distance, and a repeatable source level.

### The takes, in order

Each take records the hydrophones for the length of the played file plus about 30 s (20 s
before playback starts and 10 s after it ends). "Play" is the file the PC sends to the
projector; "nothing" means the projector is silent and the hydrophones record the pool as it
is. Distances are from projector to hydrophone, at the same depth, on the projector's axis.

| # | Take id | Distance | Play | Length | What it is for |
|---|---|---|---|---|---|
| 0 | `dryrun` | bucket | `anchor.wav` | 1.2 min | Desk test of the whole chain, projector in a bucket of water. Must print `dry run: PASS`. Not scored. |
| 1 | `ref_sweeps` | 1 m | `sweeps.wav` | 1.0 min | Chain reference: measures the projector + water + hydrophone response close up. |
| 2 | `ref_speech` | 1 m | `pilot.wav` | 2.7 min | Chain reference speech (20 sentences). |
| 3 | `pilot_speech` | 3 m | `pilot.wav` | 2.7 min | **Pilot.** Score it with plain Whisper (C0) right away: see section 5.6. |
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

The level tone `tone_1k.wav` is played once before take 1, only to set the amplifier knob. The
distances depend on the pool: if it is too small for 6 m, plan with other `--distances` (the
take ids follow, for example `p4p5_speech` for 4.5 m). Without an air pump, plan with
`--no-bubbles` and skip takes 16 and 17.

### Why each kind of take exists

- **Dry run (`dryrun`).** The full chain (PC, DAC, amplifier, transformer, projector,
  hydrophones, both Daisy boards, capture machine) is tested at the desk with the projector
  submerged in a bucket and the level just above minimum. Its files must pass the same chirp QC
  as a pool take. It catches wiring, naming and copy mistakes before the pool day. It is never
  imported or scored.
- **Chain reference (`ref_sweeps`, `ref_speech`, at 1 m).** Close to the projector the direct
  sound dominates and the pool adds little, so these takes measure the transducer chain
  itself: the LL916C response (including its notch near 5 kHz), the transformer and the
  hydrophone. The sweeps give the chain's impulse response (the R1 reference for the intrusive
  metrics), and the speech gives the C0 WER of the chain alone, which tells the reader how much
  of the error at larger distances comes from the water path rather than from the loudspeaker.
- **Pilot (`pilot_speech`, at 3 m) and the decision rule.** The pilot plays 20 sentences that
  are not in the test set, from speakers who are not in the test set either (they come from
  LibriSpeech dev-clean; the test set is from test-clean). It is scored on site with C0. The
  rule was registered before any recording (2026-11-19): if the pilot C0 WER is **10 % or
  more**, the quiet recordings are already hard and they are the primary condition; if it is
  **under 10 %**, quiet recordings would be too easy to tell the systems apart, so the primary
  condition becomes the quiet recordings with real pool noise added at 0 dB SNR. Using unseen
  sentences keeps the decision from depending on the test material. The decision changes
  nothing at the pool: every take is recorded either way.
- **Per distance (1, 3 and 6 m by default).**
  - `p<d>_noise`: one minute with nothing playing. It measures the pool's background noise at
    that position (the SNR of the speech takes) and is the noise source that
    `mix_real_noise.py` adds to the speech for the added-noise conditions.
  - `p<d>_sweeps`: exponential sine sweeps. They give the pool's impulse response at that
    distance (reverberation time, direct-to-reverberant ratio, clarity C50, arrivals) to compare
    with the simulator.
  - `p<d>_speech`: the main test set, 200 sentences. The same file is played at every distance,
    so every sentence exists at every distance and the comparisons between distances and between
    systems are paired.
  - `p<d>_anchor`: the first block of the test set again, at the end of the distance. Comparing
    it with the same block at the start of `p<d>_speech` shows recorder clock drift and any level
    change during the take (a level drift over 1 dB is flagged).
- **Bubble pass (at 3 m, air stone running).** `p3bub_noise` records bubble noise alone, which
  is mixed into the quiet cuts as a second added-noise condition. `p3bub_speech` plays a
  subset of the test sentences with real bubbles in the water, as a live check of what the
  added bubble noise approximates.
- **No thruster.** The earlier plan had thruster on/off blocks (ABBA). It was retired on
  2026-11-19; nothing in this session runs a thruster.

## 2. The six audio files: content and how they are built

All six files are mono, 48 kHz, 24-bit WAV, in `data/bench/v1/session/`. They are not in git
(354 MB together). [`AUDIO_FILES.md`](AUDIO_FILES.md) has the hashes, and section 5.2 shows how
to get them.

| File | Length | Content | Played in takes |
|---|---|---|---|
| `tone_1k.wav` | 1.0 min | 1 kHz sine at −26 dBFS RMS | level setting only (amplifier knob) |
| `sweeps.wav` | 1.0 min | 1 sync chirp, then 4 sine sweeps 150 Hz to 20 kHz | `ref_sweeps`, `p1_sweeps`, `p3_sweeps`, `p6_sweeps` |
| `pilot.wav` | 2.7 min | 20 pilot sentences in 3 blocks | `ref_speech`, `pilot_speech` |
| `speech.wav` | 27.5 min | **The test set:** 200 sentences in 23 blocks | `p1_speech`, `p3_speech`, `p6_speech` |
| `anchor.wav` | 1.2 min | Test block 0 again (9 sentences) | `dryrun`, `p1_anchor`, `p3_anchor`, `p6_anchor` |
| `bubble.wav` | 9.5 min | 8 of the 23 test blocks (68 sentences) | `p3bub_speech` |

### Where the sentences come from

The speech is [LibriSpeech](https://www.openslr.org/12) (OpenSLR 12, read English audiobooks,
16 kHz, CC BY 4.0). `scripts/make_playlists.py --plan pool` selects three sets, all
deterministic from the seed 20261027 and limited to utterances of 2 to 15 s
(`uwse/bench/librispeech.py`):

- **v0-test (200 utterances):** 40 speakers drawn at random from test-clean, 5 utterances each.
  This is the test set, played in `speech.wav`.
- **v0-pilot (20 utterances):** 20 dev-clean utterances, one per speaker, none of them in v0-dev.
  LibriSpeech dev-clean and test-clean have no speakers in common, so no test sentence or test
  speaker is heard before the decision rule is applied. The rule and the ids are recorded in
  `data/bench/v1/selection/pilot_rule.json`.
- **v0-dev (40 utterances):** dev-clean, round-robin over speakers. In the pool plan it is
  selected only so that the split checker can prove that the sets are disjoint; it is not played.

(The 2026-11-19 amendment first said "200 v0-test and 40 v0-dev utterances"; the correction
of 2026-12-01 in the frozen record and `PROTOCOL.md` now match the bench: 200 v0-test only.)

### How each sentence is prepared

Each utterance is resampled from 16 kHz to 48 kHz, normalized to −26 dBFS RMS, turned down
further if its peak would pass −1 dBFS (the cut is logged), given 5 ms fades, and low-passed at
8 kHz with a zero-phase Butterworth filter, so the projector is not driven above the speech band
and the timing is not shifted (`uwse/bench/playlist.py`, `prepare_utterance`).

### Blocks and sync chirps

Sentences are grouped into **blocks** of about 60 s of speech (shuffled with the seed, so the
speakers mix). Every block has its own pair of sync chirps:

```
[0.5 s silence][chirp 0.25 s][0.5 s][utt 1][1.0 s][utt 2] ... [utt N][0.5 s][chirp 0.25 s][2.0 s silence]
```

The chirp is a linear FM sweep from 500 Hz to 8 kHz in 0.25 s, with a Tukey(0.1) window and a
−20 dBFS peak. The same function makes the played chirp and the matched-filter template
(`uwse.evaluation.align.lfm_chirp`). Because each block starts and ends with a chirp, the import
finds every block on its own in the recording and measures the recorder's clock drift from the
chirp spacing. A missed chirp affects one block, not the take. Each block's exact sample
positions (chirps, every utterance, the gain applied) are stored in
`data/bench/v1/blocks/<block>.json`.

The test set packs into 23 blocks (`v0-test_000` to `v0-test_022`, about 71 s each on average, or 72 s with the 1 s gap
that follows each block in `speech.wav`), and the
pilot into 3 blocks.

### The six files

`scripts/make_session_audio.py --bench data/bench/v1` joins the blocks into one file per
**program**, with 1 s of extra silence between blocks, and writes a `.json` index next to each
file (which block starts at which sample):

- `pilot.wav`: the 3 pilot blocks.
- `speech.wav`: all 23 test blocks, once.
- `anchor.wav`: test block `v0-test_000` (9 sentences) on its own.
- `bubble.wav`: 8 test blocks spread evenly over the set (`000, 003, 006, 009, 013, 016, 019,
  022`), about 9.5 minutes (the rule's target is 10), chosen by a fixed rule recorded in `selection/bubble_rule.json`.
- `sweeps.wav`: 0.5 s of silence, one sync chirp, 1 s of silence, then 4 repeats of a 10 s
  exponential sine sweep from 150 Hz (the LL916's lower limit) to 20 kHz followed by 5 s of
  silence. The sweep peaks at −20 dBFS, and its level below about 300 Hz is reduced by up to
  12 dB so the projector is not over-driven at low frequencies (the deconvolution undoes this
  shaping). The `.json` gives each sweep's start sample.
- `tone_1k.wav`: 60 s of a 1 kHz sine at −26 dBFS RMS, the same RMS as the speech target, with
  50 ms fades. The chain from the file to the projector is linear, so the voltage this tone
  produces at the amplifier fixes the drive of every other file (section 4).

A program longer than 35 minutes would be split into parts (`speech_1.wav`, `speech_2.wav`, …);
none is. Finally the script writes `data/bench/v1/SHA256SUMS.txt`, the hash of every one of the
75 bench files.

The files must be played only through `run_session.py take`, never from a media player: the
take command logs what was played and when, and the import relies on the `.json` indexes of the
exact files that were played. **The bench is never rebuilt after the first take.**

## 3. What is recorded

- **Sensors:** four hydrophones, each through its preamp into a Daisy Seed board. Daisy A (USB
  serial `376636603433`) records hydrophones ch0 and ch1; Daisy B (`376C36573433`) records ch2 and
  ch3 (`configs/session_channels_v1.json`). **ch0 is the scored channel**; the others are kept for
  later analysis. Each hydrophone keeps its channel id for the whole session.
- **Format:** one 2-channel WAV per board per take, 96 kHz, 24-bit, written by
  `scripts/record_daisy.py` on the capture machine. Next to each WAV it writes a sidecar
  `<wav>.json` with the board, port, rate, sample count and the number of USB frame drops
  (`dropped`, which must be 0).
- **Clocks:** the two boards have separate clocks and are not synchronized to each other or to the
  PC. There is no loopback cable. Every file is aligned later on the chirps its own hydrophones
  hear, block by block, which also corrects each board's clock drift.
- **Length:** each recorder runs for the played file's length plus 30 s (`--seconds` in the
  printed command): it starts 20 s before the PC starts playback and stops by itself 10 s after
  the file ends.
- **File names:** `sessions/<date>_s2/raw/<recorder>/s2_<take>_<recorder>.wav`, for example
  `sessions/2026-12-06_s2/raw/daisyA/s2_p3_speech_daisyA.wav`. A redo of a take is attempt 2, 3, …
  and gets `_r<k>` before the recorder name: `s2_p3_speech_r2_daisyA.wav`. The dry run goes to
  `sessions/<date>_s2/dryrun/raw/<recorder>/` instead. No file is ever overwritten:
  `record_daisy.py` refuses an existing file and `take` refuses to log the same attempt twice.
- **Where the files go:** the capture machine writes them under the same relative path inside
  its own copy of the project. After each take they are copied (WAV and `.json`) to the same
  path on the PC, where `verify`, `check` and the import read them.
- **Metadata:** every `take` appends a row to `sessions/<date>_s2/takes.jsonl` with the time,
  the file played, the measured distance, depths, orientation, water temperature, the DMM
  reading, the brick voltage, recorder gains, the pump state and notes. `verify` and `check`
  append their results to the same file.
- **Size:** about 1.15 MB/s for both boards together, so roughly 8 to 9 GB for the session.

## 4. The chain and safety

```
PLAYBACK (PC: Windows or macOS)
  PC --USB-C--> UGREEN USB-C DAC --3.5 mm to RCA--> Fosi M03 amp (AUDIO IN, switch on PBTL)
  Fosi SPK OUT + / - (banana) --> banana-to-1/4" adapter --> 1/4" cable --> AC205C box
  AC205C --3-pin Conxall--> LL916C projector (50 ft cable), at least 1 m deep

RECORDING (capture machine: Linux laptop, Orin, or a Mac)
  4 hydrophones --> preamps --> Daisy A (hyd 0, 1) and Daisy B (hyd 2, 3) --USB--> capture machine
```

**Safety rules (they also apply to the desk dry run):**

- **The amplifier is bridged.** Both speaker terminals are live and neither is ground. Connect
  only SPK OUT + and − to the AC205C. Never tie either terminal, the AC205C primary or a cable
  shield to any ground (not the DAC, a laptop, an RCA shield or a meter's ground). Measure with a
  battery multimeter, floating, on AC volts, across those two terminals.
- Amplifier and power brick on a tested GFCI outlet (press TEST first), on dry ground away from
  the water.
- **Nobody in the water while the projector plays.** If someone must be in the water, the source
  level must stay at or below about 150 dB re 1 µPa @ 1 m.
- Never drive the projector in air. It goes at least 1 m below the surface.
- Power up with the knob at minimum: DAC first, then the amplifier. Power down in the reverse
  order.

**Level.** The plan level is **157.5 dB re 1 µPa @ 1 m** (nominal, speech-active), with the
Fosi M03 on its 32 V brick. `run_session.py levels` converts this to the tone voltage to dial in:

- On `data/bench/v1` it prints **1.52 Vrms** for the 1 kHz tone, measured on the DMM across the
  amplifier's SPK OUT + and −. The AC205C steps the voltage down 25:20, so the projector sees
  about 1.22 Vrms.
- At that setting the loudest speech file (`speech.wav`, active RMS −24.2 dBFS, crest factor
  about 23 dB) peaks at 27.1 V at the amplifier, under the limit of 0.9 × 32 V = 28.8 V. Above
  about 158 dB the 32 V brick would clip the speech peaks; with a 48 V brick use 160 dB and
  `--brick-v 48`.
- 160 dB is the warning ceiling for the speech files, not the target. The hard cap is 20 Vrms at
  the projector (25 Vrms on the DMM at the amplifier).
- The source level is a nominal estimate from the LL916's published sensitivity (180 dB at
  20 Vrms, 1 kHz). It is not calibrated, and the analysis does not depend on it.

## 5. The day, step by step

### 5.1 Machines and software

| Machine | Job | OS | Conda env |
|---|---|---|---|
| Playback PC | plays the files, runs every check, import and the pilot scoring | Windows or macOS | `uwse` (full), or `uwse-session` if it does not score |
| Capture machine | runs only `record_daisy.py`, one per Daisy board | Linux (laptop or Orin) or macOS | `uwse-session`, or any Python 3 with numpy, soundfile and pyserial |
| Scoring machine | Whisper scoring and enhancement after the session | Windows with an NVIDIA GPU (CUDA) | `uwse` |

Install (once per machine, from the project folder). The light env is the same on every OS:

```
conda env create -f environment-session.yml     # env "uwse-session": session tools only, no torch
conda env create -f environment.yml             # env "uwse", Windows/Linux with CUDA
xcode-select --install                          # macOS, once, before environment-mac.yml (pesq compiles)
conda env create -f environment-mac.yml         # env "uwse", Apple Silicon on macOS 14 or later (see CODE.md)
```

Notes for every command below:

- **`python` or `python3`.** Inside an activated conda env, `python` is the env's interpreter on
  macOS, Linux and Windows, so the commands use `python`. Outside conda on macOS or Linux, use
  `python3`.
- **Paths.** The commands use forward slashes. They work unchanged in macOS Terminal (zsh),
  Linux bash, Windows PowerShell and Git Bash. Each command is on one line because the line
  continuation character differs (`\` in zsh/bash, a backtick in PowerShell).
- **Placeholders.** Replace `<date>` with the day (for example `2026-12-06`), `<take>` with the
  take id, `<N>` with the audio device number, and `L W D` with the pool size in metres.
- The capture machine needs the repository with the `research/` layout intact, because
  `record_daisy.py` imports `../whisper_ivc/daisy_stream.py`. It needs no bench and no session
  folder: `run_session.py` never runs there.

### 5.2 At the desk, before the day

1. **Get and check the audio** (playback PC):
   `python scripts/get_audio.py`
   It checks that LibriSpeech dev-clean and test-clean are in `data/librispeech/LibriSpeech/`
   (if not, it prints the download commands for macOS/Linux and Windows; or run
   `python scripts/get_audio.py --download`), builds `data/bench/v1` if `speech.wav` is missing,
   and checks the six files against their SHA-256. It must end with `All six files match`.
   On a second machine, copying the whole `data/bench/v1` folder from the machine that built it
   is safer than rebuilding (see [`AUDIO_FILES.md`](AUDIO_FILES.md)); then run the same command
   to check the copy.
2. **Find the USB DAC's device number** (playback PC):
   `python -c "import sounddevice as sd; print(sd.query_devices())"`
   Use its index (the number at the start of its line) or a unique part of its name (for
   example `--device UGREEN`) as `--device` in every `tone` and `take`. The index can change
   when devices are plugged in or out, so re-check it at the pool; the name does not change.
3. **Write the session plan** (playback PC; fill in the pool size):
   `python scripts/run_session.py plan --bench data/bench/v1 --session 2 --channel-map configs/session_channels_v1.json --session-dir sessions/<date>_s2 --distances 1 3 6 --pool-length-m L --pool-width-m W --pool-depth-m D --date <date>`
   This writes `sessions/<date>_s2/` with `session.json`, `RUN_SHEET.md` (safety, level steps,
   take order, the Daisy command lines and a log table), `daisy_cmds.txt` and one
   `utterances_<take>.tsv` per speech take. **Print `RUN_SHEET.md`** and log every take on it.
   Choose distances that leave at least 1 m to the far wall.
4. **Expected level** (playback PC):
   `python scripts/run_session.py levels --session-dir sessions/<date>_s2 --target-sl-db 157.5 --brick-v 32`
   It prints the tone voltage to set (about 1.5 Vrms on the DMM at the amplifier) and the
   predicted peak drive. Always pass `--target-sl-db 157.5`: the default is 160.
5. **Test the capture machine.** Give your user access to the serial ports (Linux: add it to
   the `dialout` group, then log in again; macOS needs nothing). With both boards plugged in:
   `python scripts/record_daisy.py --list-ports`
   shows each port with its USB serial (Linux `/dev/ttyACM*`, macOS `/dev/cu.usbmodem*`). Then
   record 10 s from each board:
   `python scripts/record_daisy.py --board 376636603433 --rate 96000 --seconds 10 --out /tmp/testA.wav`
   and the same with `376C36573433` and `/tmp/testB.wav`. Each file must have 2 channels at
   96 kHz and each sidecar must say `"dropped": 0`. On macOS, if `--board` does not find a board,
   pass the port from `--list-ports` as `--port /dev/cu.usbmodem…`. Check the clock and that
   about 10 GB are free.

   **Keep the capture machine awake.** A speech take records for about 28 minutes with nobody
   touching the machine, and an idle laptop that sleeps or suspends breaks the take (the stream
   stalls, ends early or drops frames). Run it on mains power. On macOS, keep a second Terminal
   window open with `caffeinate -dis` for the whole session (or start each recorder line with
   `caffeinate -i`). On Linux, turn off automatic suspend in the power settings, or run the
   session inside `systemd-inhibit --what=sleep:idle bash`. Test it: leave the machine untouched
   for 30 minutes with a recorder running and check `"dropped": 0`.
6. **Bucket dry run (take 0).** Wire the full chain with the projector in a bucket of water,
   knob just above minimum (tone about 0.1 Vrms), and run `dryrun` exactly like a pool take
   (section 5.4). `python scripts/run_session.py check --session-dir sessions/<date>_s2 --take-id dryrun`
   must print `dry run: PASS`. If the chirps are too weak, raise the knob a little (at most about
   0.3 Vrms) and redo it as attempt 2.
7. If time allows, run the pilot scoring commands (section 5.6) once on test data, so Whisper
   large-v3 is downloaded and cached before the pool day.

### 5.3 At the pool, once

1. Rig the projector and hydrophones: same depth (projector at least 1 m deep), hydrophone on
   the projector's axis, projector rotation marked and kept for the whole session. Log the pool
   size, water temperature and photos. Tap each hydrophone and check the right Daisy channel
   moves.
2. Power up with the amplifier knob at minimum. Play the tone:
   `python scripts/run_session.py tone --session-dir sessions/<date>_s2 --device <N>`
   Raise the knob only until the DMM reads the voltage printed by `levels` (about 1.52 Vrms).
   **Tape the knob** and never touch it again.
3. Check the setting:
   `python scripts/run_session.py levels --session-dir sessions/<date>_s2 --tone-vrms <reading> --brick-v 32 --target-sl-db 157.5`
   It prints the target again and how far the reading is from it. No warnings means go. At the
   plan level the 160 dB ceiling is 2.5 dB away, so a reading a little high passes silently; the
   first warning above the target is the brick-clip warning ("peak drive … the amplifier will
   clip", from about 1.62 Vrms with the 32 V brick). Stay at the printed target (within about
   0.05 Vrms), trim the knob down on any warning, and re-check. Write the reading and the brick
   voltage on the run sheet. (Without `--target-sl-db`, `levels` reuses the target of the desk
   run's `levels.json`.)

### 5.4 Every take, in the order of the table

1. **Capture machine: start both recorders.** Type or paste the take's two `record_daisy.py`
   lines from `RUN_SHEET.md` (or `daisy_cmds.txt`), from the project folder. They look like:
   ```
   python scripts/record_daisy.py --board 376636603433 --rate 96000 --seconds 1682 --out sessions/<date>_s2/raw/daisyA/s2_p1_speech_daisyA.wav &
   python scripts/record_daisy.py --board 376C36573433 --rate 96000 --seconds 1682 --out sessions/<date>_s2/raw/daisyB/s2_p1_speech_daisyB.wav &
   wait
   ```
   The same lines work in Linux bash and macOS zsh, in the terminal that is kept awake (5.2
   step 5). To print them on the PC instead:
   `python scripts/run_session.py daisy-cmds --session-dir sessions/<date>_s2 --take-id <take>`.
   Add `--python python3` if the capture machine has no conda env, and
   `--linux-sdir <path>` if its session folder is somewhere else (posix path, absolute or
   relative to its project folder).
2. **Playback PC, within 20 s:**
   `python scripts/run_session.py take --session-dir sessions/<date>_s2 --take-id <take> --device <N> --distance-m <measured> --speaker-depth-m <m> --hyd-depth-m <m> --orientation <mark> --water-temp-c <T> --amp-vrms <reading> --brick-v 32 --pump off`
   It streams the file to the DAC, prints the cues (safety reminder, block starts) and logs the
   take. For noise takes nothing plays: keep quiet. For the bubble takes start the air stone
   first and pass `--pump on`.
3. **Copy the files** (WAV and `.json`) from the capture machine to the same path on the PC:
   `sessions/<date>_s2/raw/daisyA/` and `raw/daisyB/` (the dry run: `dryrun/raw/...`). A USB
   stick works, or from the PC (Windows 10/11 and macOS both have `scp`):
   `scp "<user>@<capture-host>:<project>/sessions/<date>_s2/raw/daisyA/s2_<take>*" sessions/<date>_s2/raw/daisyA/`
   and the same for `daisyB`.
4. **Check the files are complete:**
   `python scripts/run_session.py verify --session-dir sessions/<date>_s2 --take-id <take>`
5. **QC the alignment:**
   `python scripts/run_session.py check --session-dir sessions/<date>_s2 --take-id <take> --run-import`
   Speech, anchor and dry-run files must print `PASS` (every chirp found, no flagged block, no
   clipping); noise and sweep takes print `OK … present`. `--run-import` imports the take at
   once (minutes per channel; it can also wait until the end of the day). It is required for
   `pilot_speech`.

A take that fails is redone **before the rig moves**, as attempt 2 (then 3, …): use the attempt-2
Daisy lines at the end of `daisy_cmds.txt` (or `daisy-cmds --attempt 2`) and pass `--attempt 2`
to `take`. Redo only for QC reasons (missed chirps, clipping, frame drops, a wrong setup), never
because of a transcript.

### 5.5 Timing

Playback is about 111 minutes. With the dry run done at the desk, the rest of the day is rigging,
the level procedure, three rig moves, the copies and checks after each take, and the pilot
scoring: plan for 3.5 to 4 hours at the pool.

### 5.6 The pilot decision (after take 3)

`check --run-import` on `pilot_speech` already imported it into `data/real/v1_s2/pilot`. Then:

```
python scripts/make_score_manifest.py --align data/real/v1_s2/pilot/align.jsonl --bench data/bench/v1 --out data/real/v1_s2/pilot/score
python scripts/pilot_wer.py --manifest data/real/v1_s2/pilot/score/manifest.jsonl --out data/real/v1_s2/pilot/pilot_wer.json --device cuda
```

On a Mac use `--device mps` (Apple Silicon) or `--device cpu`. Both work but are much slower
than CUDA for Whisper large-v3, and they decode in fp32 rather than the fp16 of the frozen CUDA
protocol, so a WER very close to 10 % could in principle round differently. The device is
recorded in the json, and an fp32 decode gets its own transcript-cache key (`…+guard+fp32-mps`),
so a stopped Mac run is never mixed into a later CUDA run. If a CUDA machine is at the pool, use it for the pilot.

- **WER of 10 % or more:** QUIET primary (the quiet recordings are the primary comparison).
- **Under 10 %:** ADDED-NOISE primary (the quiet recordings with real pool noise mixed in at
  0 dB SNR).

Write the WER and the decision on the run sheet. `pilot_wer.json` is written once; never re-run
it with `--overwrite` to change the decision. Nothing changes at the pool: record every take.

### 5.7 End of the session

1. Power down: amplifier off first, then the DAC. Log the final water temperature and take photos.
2. Every take's files must be on the PC, and the full check must pass:
   `python scripts/run_session.py verify --session-dir sessions/<date>_s2`
3. **Two backup copies before leaving the pool:** copy the whole `sessions/<date>_s2/` folder to
   two drives. Keep the originals on the capture machine until the lead has the copies.

## 6. After the session: from recordings to the abstract

Keep `sessions/<date>_s2/` and `data/real/v1_s2/`. Every step below reads the previous step's
output, and the exact commands are in the checklist, sections 5 and 6. The heavy scoring runs on
the Windows CUDA machine in the `uwse` env; the steps before it also run in `uwse-session` on any
OS.

Moving the data between machines: copy `sessions/<date>_s2/` and `data/real/v1_s2/` to the same
place inside the scoring machine's project folder. The import and the score manifests store
every cut path relative to the project folder with `/` separators, so a Mac-made
`align.jsonl` or `manifest.jsonl` opens on Windows and the other way round. Files written by an
older version of the code may still hold absolute or backslash paths; the loaders find those
too, as long as the copy keeps the `data/real/...` layout. If anything reports a missing cut,
rerun the import (`import_cmds.txt`) and `make_score_manifest.py` on the scoring machine.

1. **Same-day analysis** (CPU): `python scripts/analyze_session.py all --session-dir sessions/<date>_s2`
   writes `sessions/<date>_s2/analysis/`: impulse responses, decay curves, T20/T30, DRR, C50
   and drift per sweep take (including the chain reference), and band levels and spectra per
   noise take. The levels are uncalibrated, so compare them only within a channel.
2. **Import** (CPU, minutes per channel): the lines in `sessions/<date>_s2/import_cmds.txt`
   (written by `check`; one per take and recorder, the latest attempt that passed QC), or
   `check --run-import` per take. Each import (`scripts/import_recording.py`, method in
   `uwse/bench/ingest.py`):
   - finds the coarse start of the played file in the recording by matching the chirp pattern;
   - detects each block's two chirps with a matched filter (a chirp below 6 dB peak-to-sidelobe
     ratio, or far from where it should be, is replaced by the take-level clock fit and the block
     is flagged);
   - measures the clock drift per block from its chirp spacing (limit 200 ppm), resamples the
     recording onto the playback clock, and cuts every utterance with 0.25 s of padding on each
     side;
   - writes `wav/<utt_id>.wav` cuts (48 kHz) and `align.jsonl` (one row per cut: block, channel,
     raw sample range, drift, flags, transcript), plus `blocks_<take>.json` with every chirp's
     time and quality.

   Utterance ids look like `v0_s2_p3_b03_ch0_1089-134686-0000`: release, session, position,
   block, hydrophone channel, LibriSpeech id. Imports are routed by take, so the main
   `data/real/v1_s2/align.jsonl` holds only the per-distance speech and anchor cuts (the quiet
   condition); the chain reference goes to `chainref/`, the pilot to `pilot/` and the live bubble
   pass to `bubble/`.
3. **Score manifests** (`scripts/make_score_manifest.py`): for each cut on the scored channel
   ch0 it cuts the clean reference R0 (the played utterance) from the block WAV with the same
   padding and shifts it by the fine lag against the recording (within ±20 ms, sub-sample), so
   that the voice-activity detector on R0 marks exactly where the speech is in the cut. It
   writes one row per system and cut: C0 (the cut as recorded) and, with `--c8`, C8 (the same
   cut, decoded with the LoRA merged in). Anchor repeats are left out.
4. **Pilot and chain-reference WER** (`scripts/pilot_wer.py`): C0 with the frozen decode
   (Whisper large-v3, beam 5, temperature fallback, a length cap, loudness normalized to
   −26 dBFS on the R0 speech), corpus WER with a speaker-cluster bootstrap 95 % CI. The pilot run
   applies the decision rule; `--role chainref` gives the chain-reference WER only.
5. **Added real noise** (`scripts/mix_real_noise.py`): the recorded noise-only takes are mixed
   into the quiet cuts at **0 and 5 dB SNR**, measured over 500 to 8000 Hz on the R0
   speech-active samples. Pool noise comes from each distance's own `p<d>_noise` take, bubble
   noise from `p3bub_noise`. The noise segment of each cut is chosen deterministically (seed 0)
   and is the same at both SNRs. The water path of the speech stays real; these conditions are
   always labelled as added noise.
6. **Score everything** (`scripts/score_session.py`, GPU, hours): runs `scripts/score.py` with
   the frozen settings for every condition (quiet, pool 0/5 dB, bubble 0/5 dB, the live bubble
   pass) and every distance. It refuses to decode with any C8 checkpoint other than the frozen
   one (sha256 `5063f02f…`). It reports corpus WER for C0, C8 and the enhancers C1, C2 and C10
   with speaker-cluster bootstrap 95 % CIs (10000 resamples), and the **paired** difference
   C8 − C0 (and each enhancer − C0) with a paired speaker-cluster bootstrap CI (2000 resamples):
   speakers, not single utterances, are resampled, because utterances of one speaker are not
   independent. `--splits v0-test` keeps only the test sentences, as the endpoint requires.
   Hallucination and substitution flags are reported but never filter the primary endpoint.
7. **Paper numbers** (`scripts/make_paper_numbers.py --results runs/score/v1_s2`): writes
   `paper/results_real.tex` (LaTeX macros for every WER, CI and difference, plus the pilot
   decision that selects the primary condition) and `paper/fig_real.pdf` (the figure needs
   matplotlib; run the `--fig-only` command it prints with a Python that has it).
   `paper/oceans2027_abstract.tex` reads both, picks the results paragraph from the pilot rule
   and builds with `latexmk`. A missing number is typeset as a bold `??`; there must be none in
   the final abstract, which is due on 15 January 2027.
