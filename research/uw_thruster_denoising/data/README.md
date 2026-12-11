# data/

Everything under `data/` is git-ignored except this file.

- `uw_thruster/` holds the raw recordings from 2026-12-09. It has its own
  `README.md`, which covers the setup, the source file and the three takes.
  Treat it as read-only.
- `prepared/` is generated from `uw_thruster/` by

  ```
  python scripts/prepare.py --data data/uw_thruster --out data/prepared
  ```

  It takes about 10 minutes on a laptop CPU and is torch-free.

## data/prepared/

Audio is 16 kHz mono 32-bit float WAV. "Source time" means time in
`uw_thruster/source/speech_10min.wav`. Every hydrophone channel is aligned on
its own, because ch0/ch1 and ch2/ch3 sit on two Daisy boards with independent
clocks (about 237 ppm drift against the playback).

**Playback stopped early in every take.** It stopped about 0.7 s into
sentence 58, at about 476.5 s source time. Sentences 0–57 were played in
full, and block 7 (sentences 61–67) is not in any recording. Sentences 58–60
are cut but marked `played: false`, and 61–67 have no cut. The test side
therefore has 23 usable sentences (35–57), not 33. The train side (0–34) is
complete.

### `alignment.json`

One entry per take (`clean_nothruster`, `L1_pwm1367`, `L2_pwm1313`):

- `level`: `clean`, `L1` or `L2`.
- `speech_start_s`: the coarse offset from `takes.json`.
- `fs_take`: the take's sample rate.
- `played`: the sorted indices of the sentences played in full.
- `playback_stop_source_s`: the source start time of the first sentence not
  played.
- `channels`: `"0"`…`"3"`, each a list of 8 `BlockAlign` records, one per
  block. Each record has these fields:
  - `block`, `ch`.
  - `t1_s`, `t2_s`: the take times of the block's two chirps.
  - `drift_ppm`.
  - `psr_db`: the weaker chirp's matched-filter margin, or null when no chirp
    was used.
  - `method`: one of `chirp`, `chirp1+drift`, `chirp2+drift`, `speech` or
    `missing`. These are defined in `uwse/thruster/align.py`.

  Source time τ inside block b maps to take time as
  `t1 + (τ − c1)·(1 + drift_ppm·1e-6)`, where `c1` is the block's first chirp
  in source time.

### `cuts/{take}/ch{c}/{idx:02d}.wav` and `cuts/index.jsonl`

A cut covers the source interval `[start_s − 0.25, end_s + 0.25]` of sentence
`idx`. It is drift-corrected onto the source clock and resampled to 16 kHz.
Blocks marked `missing` produce no cuts.

`index.jsonl` has one JSON row per cut, with these fields:

| field | meaning |
|---|---|
| `take`, `level` | take name, and `clean` / `L1` / `L2` |
| `ch`, `idx`, `block`, `side` | channel, sentence index (0–67), block (0–7), `train` (blocks 0–3) or `test` (blocks 4–7) |
| `item_id`, `text` | LibriSpeech utterance id and transcript |
| `path` | the WAV path, relative to `data/prepared/` |
| `drift_ppm`, `method`, `psr_db` | from the block's `BlockAlign` |
| `played` | whether the sentence was played in full in this take. Evaluate only rows with `played: true`. |
| `presence` | envelope correlation of the cut with the source, from `sentence_presence` |
| `lag_samples` | integer lag, in 16 kHz samples, of this cut against the clean-take cut of the same `ch`/`idx`. It is measured by `fine_lag` within ±20 ms on copies band-limited to 300–4000 Hz, and is 0 for the clean take. Positive means the noisy cut is late. The evaluator shifts the reference: `ref_aligned[n] = clean[n − lag_samples]`. |
| `lag_psr_db`, `lag_peak` | the peak-to-sidelobe ratio and normalized peak of that cross-correlation |

### `irs/ch{c}.wav` and `irs/fit.json`

Each file is a pool impulse response, from the speaker to hydrophone `c`. It
has 8000 taps (0.5 s), and lag 0 is at index 160 (10 ms), so the taps cover
lags from −10 ms to 490 ms. It is estimated with
`uwse.thruster.irs.estimate_ir_multi` from the clean take, using train-side
sentences only. The input x is the 16 kHz source, and the output y is the
clean-take cut extended to `end_s + 0.75 s`, so the reverberant tail stays
inside y. Units are the source-to-hydrophone gain at full scale.

`fit.json` holds, per channel:

- `train_fit_db_median`, `train_fit_db_mean`, `train_fit_db_max`: the fit
  error `10·log10(|y − x∗h|² / |y|²)` on the train sentences.
- `test_fit_db_*`: the same on the played test sentences. This is for
  information only. The IR never sees the test sentences.
- `peak_index`, `peak_delay_ms`: the position of the IR's largest tap.

### `noise/{L1,L2}_ch{c}.wav` and `noise/stats.json`

These files hold thruster noise only, for channel c of take L1 or L2. The
noise is taken from the train side's speech-free gaps, from
`uwse.thruster.noisebank.gap_intervals(side="train", source=…)`, and comes
from the parts of the recording outside the sentences and chirps, each part
trimmed by 0.2 s. The take's pre-roll before the first chirp is added when its
300–8000 Hz level is within 3 dB of the gap noise. The pieces are joined with
10 ms equal-power crossfades. No test-side audio is used.

`stats.json` holds, per file:

- `seconds`, `gap_seconds`, `preroll_seconds`.
- `level_dbfs_300_8000`: the RMS level in dBFS, measured above 300 Hz (up to
  Nyquist, 8 kHz).
- `test_gap_seconds`, `test_gap_level_dbfs_300_8000`: the same measured on the
  test side's gaps, up to where playback stopped. This is for information
  only.

### `snr.json`

Per take and channel, the SNR on the test side, over the played test
sentences, in the 300–8000 Hz band. The speech-active samples are the 20 ms
frames of the lag-aligned clean-take cut that are within 30 dB of its loudest
frame. The fields are:

- `snr_db`: the noisy cut's active power, minus the test-gap noise power, over
  that noise power. The subtraction is done in power, not dB.
- `snr_cleanref_db`: the clean-take cut's active power over the test-gap noise
  power. This is the definition `takes.json` uses.
- `noise_level_dbfs`, `n_sentences`.

Each take also carries `takes_json_snr_db` and `takes_json_mean_snr_db` from
`uw_thruster/recordings/takes.json`, for comparison.
