# Speech recognition under underwater thruster noise

At higher thrust (L2), fine-tuning a speech enhancer cut recognition errors from **436 to 215 per 1,700 reference words**. Adapting the recognizer itself reduced errors to **289**. Both improvements held against the noisy and zero-shot baselines in this stationary pool recording series. The evidence leaves the ranking of the two adaptations unresolved.

This replication used the [original study at d3213ddfc5dd6238244ce18e60c48c3f289c504f](https://github.com/ryos17/robosub-ee/tree/d3213ddfc5dd6238244ce18e60c48c3f289c504f/research/uw_thruster_denoising). Both adaptations were trained afresh from pretrained weights with seed 0. All systems were decoded again. The original fitted checkpoints and predictions were unavailable for direct comparison.

## What changed

S0 runs Whisper large-v3 on noisy audio. S1 adds a pretrained TF-GridNet enhancer without adaptation. S2 fine-tunes that enhancer and keeps Whisper fixed. S3 applies low-rank adaptation (LoRA) to Whisper and takes noisy audio directly. The off take is a separate playback with the thrusters off.

Each level covers 23 sentences recorded on four hydrophones. All pools L1 and L2. The two WER columns show the printed percentages. Counts and relative reductions come from the fresh run. The original tables give rounded rates, which cannot uniquely recover the original counts.

| Take | System | Original WER % | Fresh WER % | Fresh errors / words | Relative reduction vs S0 |
|---|---|---:|---:|---:|---:|
| Off | Whisper | 2.4 | 2.4 | 41 / 1,700 | — |
| L1 | S0 | 8.2 | 8.3 | 141 / 1,700 | — |
| L1 | S1 | 6.6 | 6.6 | 113 / 1,700 | 19.9% |
| L1 | S2 | 5.6 | 5.7 | 97 / 1,700 | 31.2% |
| L1 | S3 | 5.1 | 12.4 | 210 / 1,700 | −48.9% |
| L2 | S0 | 25.6 | 25.6 | 436 / 1,700 | — |
| L2 | S1 | 22.0 | 22.1 | 375 / 1,700 | 14.0% |
| L2 | S2 | 13.8 | 12.6 | 215 / 1,700 | 50.7% |
| L2 | S3 | 16.2 | 17.0 | 289 / 1,700 | 33.7% |
| All | S0 | 16.9 | 17.0 | 577 / 3,400 | — |
| All | S1 | 14.3 | 14.4 | 488 / 3,400 | 15.4% |
| All | S2 | 9.7 | 9.2 | 312 / 3,400 | 45.9% |
| All | S3 | 10.6 | 14.7 | 499 / 3,400 | 13.5% |

**Two different gaps matter for S2 at L2.** The fresh absolute reduction was 221 / 1,700 = 13.00 percentage points (pp). Relative to S0, 221 / 436 = 50.69% fewer errors, compared with about 46.09% from the rounded original rates (25.6 − 13.8) / 25.6. That is **about 4.6 pp more relative reduction**. Comparing S2 alone, 13.8% − 12.647% gives **about 1.15 pp lower WER**. Subtracting the printed one-decimal rates gives 1.2 pp. These between-run differences are descriptive.

## Paired results

Each cell gives the fresh WER difference in pp, marginal 95% sentence-bootstrap interval and Holm-adjusted p. Negative values favor the first system. Differences use unrounded counts.

| Contrast | L1 | L2 | All |
|---|---|---|---|
| S1−S0 | −1.6 [−3.9, 0.3], .354 | −3.6 [−8.6, 0.5], .354 | −2.6 [−5.9, −0.1], .215 |
| S2−S0 | −2.6 [−4.8, −0.7], .029 | −13.0 [−20.2, −7.5], <.001 | −7.8 [−12.1, −4.5], <.001 |
| S3−S0 | +4.1 [−4.6, 18.7], 1.000 | −8.6 [−14.6, −4.1], <.001 | −2.3 [−9.0, 6.2], 1.000 |
| S2−S1 | −0.9 [−2.1, 0.1], .359 | −9.4 [−15.2, −4.9], <.001 | −5.2 [−8.1, −2.9], <.001 |
| S3−S2 | +6.6 [−1.2, 20.6], 1.000 | +4.4 [1.0, 8.1], .052 | +5.5 [0.7, 12.6], .052 |
| S3−S1 | +5.7 [−2.3, 19.7], 1.000 | −5.1 [−8.7, −2.1], .006 | +0.3 [−4.9, 8.0], 1.000 |

Originally, L2 changes versus S0 were −11.8 pp for S2 and −9.5 pp for S3, both adjusted p < .001. The original S3−S2 estimate was +2.4 [−1.2, 6.4], p = .629. The fresh L2 interval excludes zero, but the adjusted p of .052 exceeds .05. Only the p values account for multiple comparisons. Neither run establishes superiority between adaptations or tests equivalence. S1 alone has uncertain gains.

## Why L1 changed

The original S3 improvement over S0 at lower thrust (−3.1 pp, p = .007) did not recur. On sentence 57, channel 3, repeated decoding produced **111 insertions and two substitutions** against 30 words. S2 made zero errors there. The 113 extra errors equal the full L1 gap between S3 and S2. All observations remain in the primary estimates.

Omitting sentence 57 across all four channels removes 120 words and 114 S3 errors, including one on another channel. S2 loses one error. Both then score **96 / 1,580 = 6.08%**, against S0 at 141 / 1,580 and S1 at 112 / 1,580. This post hoc check measures influence. It cannot explain why the original run differed.

## Check the evidence

Run `python3 verify.py` here with Python 3.10+ and the standard library. It validates [the 828 count rows](evidence.csv), recomputes rates, intervals and paired tests, and prints counts after each sentence omission. [Methods and reproduction instructions](METHODS.md) cover the independent checks, training differences and limits of inference. One playback series and one fit per adaptation leave performance across sessions, moving vehicles and live diver speech open.
