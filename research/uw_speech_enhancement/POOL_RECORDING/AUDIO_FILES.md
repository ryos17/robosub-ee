# Audio files to play underwater

All six files are mono, 48 kHz, 24-bit WAV, built from LibriSpeech by the bench scripts into
`research/uw_speech_enhancement/data/bench/v1/session/`. They are **not in git**: together they
are 354 MB, and `speech.wav` alone is over GitHub's 100 MB file limit. What each file contains
and how it is built is explained in [`README.md`](README.md), section 2.

| File | Length | Content | Played in takes |
|---|---|---|---|
| `tone_1k.wav` | 1.0 min | 1 kHz sine at −26 dBFS RMS | Level setting only (amp knob) |
| `sweeps.wav` | 1.0 min | 1 sync chirp, then 4 exponential sine sweeps (150 Hz to 20 kHz) | `ref_sweeps`, `p1_sweeps`, `p3_sweeps`, `p6_sweeps` |
| `pilot.wav` | 2.7 min | 20 sentences, one per speaker, not in the test set | `ref_speech`, `pilot_speech` |
| `speech.wav` | 27.5 min | **The test set:** 200 sentences in 23 blocks, with sync chirps | `p1_speech`, `p3_speech`, `p6_speech` |
| `anchor.wav` | 1.2 min | The first block of the test set again (9 sentences) | `dryrun`, `p1_anchor`, `p3_anchor`, `p6_anchor` |
| `bubble.wav` | 9.5 min | 68 sentences (8 of the 23 test blocks), built for the bubble pass that was dropped on 2026-12-01 (no air pump) | None: frozen in the bench, not played |

Each file comes with a `.json` index (which block, and so which sentence, plays when). The
session tools use it to cut and score the recordings, so play the files only through
`run_session.py take`, never from a media player.

## Getting them

From `research/uw_speech_enhancement`, in the `uwse` or `uwse-session` conda environment, on
macOS, Linux or Windows:

```
python scripts/get_audio.py
```

The script ([`../scripts/get_audio.py`](../scripts/get_audio.py)):

1. checks that LibriSpeech `dev-clean` and `test-clean` are in `data/librispeech/LibriSpeech/`.
   If they are missing it prints the download commands for macOS/Linux (`curl` and `tar`) and
   for Windows (`curl.exe` and `tar`, both built into Windows 10 and 11). Or let it download them
   (about 0.7 GB, MD5-checked against OpenSLR): `python scripts/get_audio.py --download`;
2. builds `data/bench/v1` with the two bench scripts if `session/speech.wav` is missing (a few
   minutes on a CPU). It never overwrites a finished bench, and it refuses to write into a
   `data/bench/v1` folder that has files but no `session/speech.wav`: move such a folder aside
   first;
3. checks the six files against the SHA-256 values below and prints `OK`, `MISMATCH` or
   `MISSING` for each. It exits with 0 only when all six match.

`python scripts/get_audio.py --check-only` only checks the hashes, and `--full` also re-checks
every file listed in `data/bench/v1/SHA256SUMS.txt`.

**Rebuilding on another machine.** The build is deterministic for the same LibriSpeech files and
package versions. A rebuild on a different OS or CPU can still differ in the last bit of some
24-bit samples (floating-point rounding in resampling and filtering), and the hashes then differ.
If they do, do not record with that build: copy the whole `data/bench/v1` folder from the machine
that built the reference bench (the Windows build of 2026-11-19) and run `get_audio.py` again to
check the copy. The whole folder is needed, not just the six WAVs, because the import and the
score manifests read the block files and indexes of the exact bench that was played.

## SHA-256

```
7504aa722350dbe89fd08fd4cb049276d1b38aec564fc15a92552c5d651c99b4  session/tone_1k.wav
8f677f99c24e599abeeb2402d18ac5d858942898989048249996fdbe6cbfda0b  session/sweeps.wav
a9d7fdacabbb727aecdf42a15054f639df7328729da9276bd053261ae7a9e29a  session/pilot.wav
713aab642571db29af2ac4f31d671519b236d80dddf37311d3a067d4bd92bdc0  session/speech.wav
5b0a52684b6173d81737ad281547cdcded9965b23048cbc5043f15ffb843e58e  session/anchor.wav
412c06981a9f2af52d44fc94ff5bce9c995922e938b0fd193cda65368c736a19  session/bubble.wav
```

The same values are hard-coded in `scripts/get_audio.py`; `tests/test_get_audio.py` checks that
the two lists agree. The full manifest of the bench is `data/bench/v1/SHA256SUMS.txt` (75 files).
Its own SHA-256 is `35bf3d9c2c8ad8167d1e37f1d33614df3d896bdd4fdfc90cd45dde8ede242c58`.

To check a single file by hand: `shasum -a 256 data/bench/v1/session/speech.wav` (macOS),
`sha256sum data/bench/v1/session/speech.wav` (Linux, Git Bash) or
`(Get-FileHash data/bench/v1/session/speech.wav -Algorithm SHA256).Hash` (PowerShell).

## Building them by hand

This is what `get_audio.py` runs, with LibriSpeech under `data/librispeech`:

```
python scripts/make_playlists.py --plan pool --librispeech-root data/librispeech --out data/bench/v1
python scripts/make_session_audio.py --bench data/bench/v1
```
