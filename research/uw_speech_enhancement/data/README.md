# data/

Git-ignored except for this file. Expected layout (created by the scripts, never by hand):

```
data/
  librispeech/        LibriSpeech (OpenSLR 12), CC BY 4.0 (scripts/fetch_librispeech.py)
  lists/              utterance lists used by the C8 training configs
  rirs/               generated uwsim RIR bank (scripts/make_rir_bank.py)
  noise/              noise bank for simulated training (optional; the stationary-noise configs do not need it)
  frozen/             frozen simulated validation sets
  dev_wer_v0/         simulated dev set used to select the C8 checkpoint by WER
  nonspeech_v0/       non-speech probe set for the no-speech gate (scripts/make_nonspeech_set.py)
  bench/
    v1/               the pool-plan bench and the files played in the pool (session/*.wav); see ../POOL_RECORDING/
    v0_s1/, v0_pilot/ frozen benches of the retired S1 plan; never modify
  real/               imported pool recordings (cuts, align.jsonl, scores), for example real/v1_s2/
  external/           recordings from other projects (for example the whisper_ivc hydrophone captures)
```
