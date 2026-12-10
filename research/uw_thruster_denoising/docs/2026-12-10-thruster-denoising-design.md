# Thruster-noise denoising for hydrophone speech: design (2026-12-10)

## Goal

Answer one question on real pool recordings: when an AUV's own thrusters mask
speech picked up by its hydrophones, does a thruster-trained speech-enhancement
front end or a thruster-adapted recognizer serve Whisper better? Report speech
quality and intelligibility for the front ends, and word error rate for all
systems. This replaces the earlier sim-to-real bubble/distance study.

## Data (recorded 2026-12-09, `data/uw_thruster/`, git-ignored)

- `source/speech_10min.wav`: 68 LibriSpeech test-clean sentences in 8 blocks,
  48 kHz, chirps at every block edge; transcripts in the TSV/JSON.
- `recordings/`: four hydrophones at 96 kHz / 24-bit, three takes of the same
  playback: `clean_nothruster` (≈ +38 dB SNR over the floor), `L1_pwm1367`
  (mean −1.9 dB), `L2_pwm1313` (mean −7.4 dB). Takes start 3.77 / 8.17 /
  19.07 s before the source.

### Split (time split, no test leakage)

| Side | Blocks | Sentences | Used for |
|---|---|---|---|
| Train side | 0–3 (idx 0–34, source 0–288 s) | 35 | pool impulse responses, thruster-noise bank, real dev set for model selection |
| Test side | 4–6 (idx 35–57, source 290–476 s) | 23 | final evaluation only |

Nothing computed from test-side audio feeds training or model selection. The
training speech is LibriSpeech train-clean (disjoint from test-clean).

### Alignment

Each take is aligned to the source per block: the two chirps that frame a
block give that block's offset and the clock drift between the playback and
the Daisy (measured 236–241 ppm, per channel; the two Daisy boards differ by ~1 ppm and are aligned separately). Each recorded block is
resampled by the measured drift, then cut into sentences. The clean take is
aligned the same way, so a noisy sentence and its clean-take reference are
sample-aligned for intrusive metrics. Everything downstream runs at 16 kHz.

### Building training mixtures

- **Pool channel:** for each hydrophone, estimate the impulse response from
  the train-side clean take against the source (regularized frequency-domain
  deconvolution, 0.5 s). Check fit as the normalized error of
  source ⊛ IR against the recording on the train side.
- **Clean target:** LibriSpeech train-clean-100 (+ 360 if needed) convolved
  with one of the four measured IRs (random gain, ±2% time-stretch of the IR).
  The target keeps the pool reverberation: the job is to remove the thrusters,
  not the room.
- **Noise:** thruster noise from the train side of L1 and L2: the 1 s gaps
  between sentences (trimmed 0.2 s each side), the 5 s block gaps with the
  chirps cut out, and any pre-roll with thrusters already running. Per
  channel, both levels. Augmentation: random gain, random crop and
  concatenation, channel swap.
- **Mixing:** SNR drawn uniformly from −15 to +5 dB (300 Hz–8 kHz band),
  covering both recorded levels.
- **Real dev set:** train-side sentences of L1 and L2 (35 × 2 × 4 channels)
  against the aligned clean take. Used for checkpoint selection only.

## Systems

| ID | System | Output audio | Trained on thrusters |
|---|---|---|---|
| S0 | Whisper large-v3 on the noisy hydrophone signal | the input | no |
| S1 | URGENT-2025 TF-GridNet (`kohei0209/tfgridnet_urgent25`), zero-shot → Whisper | yes | no |
| S2 | the same TF-GridNet fine-tuned on the thruster mixtures → Whisper | yes | yes |
| S3 | Whisper large-v3 with a LoRA fine-tuned on the thruster mixtures | no | yes |

S1 isolates what thruster-specific training adds over a universal SOTA
enhancer. The clean take decoded by Whisper (no thrusters) is reported as the
ceiling.

- **S2 training:** full fine-tune of the 8.5M-parameter TF-GridNet at 16 kHz,
  loss SI-SDR + multi-resolution STFT magnitude, 4 s crops; select the
  checkpoint with the best real-dev SI-SDR. Existing `uwse/adapters/tfgridnet.py`
  + `uwse/train/` loop.
- **S3 training:** existing Whisper-LoRA trainer (`uwse/train`, config
  `c8_whisper_lora.yaml` as the template), same mixtures with transcripts;
  select by real-dev WER.

## Evaluation (test side only)

Items: 23 sentences × {clean take, L1, L2} × 4 hydrophones, plus S1/S2
outputs of the noisy items.

| Metric | Kind | Applies to |
|---|---|---|
| WER (Whisper large-v3, English, Whisper text normalizer, corpus WER) | task | S0–S3, clean take |
| DNSMOS P.835 (SIG, BAK, OVRL) and P.808 MOS | non-intrusive | inputs, S1, S2 |
| TorchAudio SQUIM objective (STOI, PESQ, SI-SDR estimates) | non-intrusive | inputs, S1, S2 |
| TorchAudio SQUIM subjective MOS (non-matching reference: a different source sentence) | non-intrusive | inputs, S1, S2 |
| PESQ-WB, ESTOI, SI-SDR against the aligned clean take, same hydrophone | intrusive | inputs, S1, S2 |

Reported per thruster level and pooled, as means with 95% cluster-bootstrap
confidence intervals (resampling sentences, all channels of a sentence kept
together), and paired differences against S0 / the noisy input. The
hydrophones are reported per channel in the full paper and pooled in the
abstract.

Caveat stated in the paper: the clean take is a separate playback, so it is a
reference for the same channel, not a sample-identical copy; intrusive scores
of the clean take against itself across playbacks are not available, so the
noise-free ceiling is reported for WER and the non-intrusive metrics only.

## Compute

lambda1 (4 × RTX 6000 Ada, idle), tmux sessions per the naming rules,
`/datasets/speech/LibriSpeech` read-only. Working copy of the repo and the
recordings under `~/robosub-ee` on lambda1; runs and checkpoints in its
git-ignored `runs/`.

## Repository changes (branch `ryota_exp`, from `main`)

- One project folder: `research/uw_thruster_denoising/` holds the library
  (the `uwse` package moved in), configs, scripts, tests, paper and docs.
- Delete the old pool plan: `research/uw_speech_enhancement/` session and
  bench tooling, `POOL_RECORDING/`, the recording protocol and checklists, the
  old paper, and library modules nothing in the new pipeline imports
  (bench/session/ingest, uwsim and irtools unless the IR estimation reuses
  them). Git history keeps all of it.
- Rewrite the READMEs (project, research index) around the thruster study.
- Paper: rewrite `paper/oceans2027_abstract.tex` (2 pages, ≤ 1000 words, due
  2027-01-15) and `paper/oceans2027_full.tex` around these results; every
  number comes from a generated `results.tex`.

## Order of work

1. Branch, data in place, env on lambda1 (uwse env + ESPnet, DNSMOS, SQUIM).
2. Alignment, split, cut lists, IR estimation, noise bank; unit tests.
3. Evaluation harness; S0 and S1 numbers and the clean-take ceiling (validates
   the metric pipeline before any training).
4. Train S2 and S3 in parallel on separate GPUs.
5. Evaluate S2 and S3, statistics, figures, `results.tex`.
6. Paper rewrite, repo cleanup, READMEs.
7. Verification: fresh clone on lambda1, rerun the evaluation from cached
   outputs and check the numbers match.

## Findings from data preparation (2026-12-10)

- **Playback stopped early in every take.** About 0.7 s into sentence 58
  (source ≈ 476.5 s) the speaker went silent in all three takes, so block 7
  and the end of block 6 were never played. Sentences 58–67 are excluded;
  the test side is idx 35–57 (23 sentences, 3 blocks). The train side is
  complete.
- **Drift** is ≈ 237 ppm and constant within a channel to a few ppm. The pool's
  multipath makes the chirp peak ambiguous, so chirps are timed by aligning the
  whole echo pattern (see `uwse/thruster/align.py`).
- **The sound path changed during block 3** of the clean take: an IR estimated
  on blocks 0–2 fits those blocks at −15 to −19 dB but the test blocks only at
  −2 to −8 dB, while an IR from blocks 4–6 fits 4–6 at −22 to −26 dB. The
  training IRs therefore come from a different geometry than the test audio,
  which makes the test a mild geometry-mismatch test. The intrusive reference
  is the clean take of the same sentence, so it carries the test geometry.
- **Noise bank:** 52.8 s per L1 file, 63.7 s per L2 file (train-side gaps plus
  pre-roll). Accepted as is; crops are drawn at random offsets.
- **Test-side SNR** (speech-active, 300–8000 Hz): L1 +1.7 dB, L2 −5.4 dB on
  average, with L2 per channel −9.3, −10.3, −0.6, −1.4 dB.

## Risks

- **Little noise:** about a minute of noise-only audio per level and channel.
  Mitigated by augmentation and the strong universal prior of S1; if S2
  overfits, freeze the early layers.
- **Clean take ≠ noisy-take speech exactly:** playback-to-playback variation
  limits intrusive scores. The train-side IR fit error (source ⊛ IR against
  the clean take) is reported as a bound on how closely two playbacks match.
- **Small test set:** 23 sentences; confidence intervals are reported and
  claims are limited to what they support.
