# uwse code guide

This document describes the `uwse` package: the code behind the underwater speech enhancement sim-to-real study (OCEANS 2027). The original specification is [`docs/history/RESEARCH_PLAN.md`](docs/history/RESEARCH_PLAN.md); the § numbers below and in the code docstrings refer to it (the docstrings still say `RESEARCH_PLAN.md`). The current real-data protocol is [`PROTOCOL.md`](PROTOCOL.md), and the operator steps of a pool session are in [`docs/RECORDING_SESSION_CHECKLIST.md`](docs/RECORDING_SESSION_CHECKLIST.md). This file covers installation, how the code maps onto the plan, how to run the tests, the smoke test and training, and which numbers are still placeholders until the pool measurements exist.

## 1. Installation

The project uses a conda environment called `uwse`, defined in `environment.yml`. It contains Python 3.10, the CUDA 12.6 build of PyTorch, NumPy 1.26.4, SciPy, soundfile, sounddevice, tqdm, PyYAML, pytest, jiwer, pystoi, pesq, openai-whisper, SpeechBrain, nara_wpe, peft, transformers, DeepFilterNet and pyroomacoustics. Three env files cover the three kinds of machine:

| File | Env name | For | Contents |
|---|---|---|---|
| `environment.yml` | `uwse` | Windows or Linux with an NVIDIA GPU: training, scoring, everything | full, torch from the CUDA 12.6 index |
| `environment-mac.yml` | `uwse` | macOS 14 (Sonoma) or later on Apple Silicon | full, torch from PyPI (CPU and MPS); same pins otherwise |
| `environment-session.yml` | `uwse-session` | any OS: the pool-session tools only (bench build, `get_audio.py`, `run_session.py`, `record_daisy.py`, import, score manifests, same-day analysis, added noise) | numpy, scipy, soundfile, sounddevice, pyserial, tqdm, pyyaml, pytest; no torch |

```
conda env create -f environment.yml          # Windows/Linux + CUDA: creates "uwse"
xcode-select --install                       # macOS, once: pesq is always compiled from source
conda env create -f environment-mac.yml      # macOS 14+ (Apple Silicon): creates "uwse"
conda env create -f environment-session.yml  # any OS, session tools only: creates "uwse-session"
conda activate uwse                          # or uwse-session
pip install -e .                             # optional; the tests and scripts also work from the project root
```

On the Windows workstation the interpreter is `C:\Users\ryota\anaconda3\envs\uwse\python.exe`. All env files pin Python 3.10. The code is compatible with 3.10 and later. Inside an activated conda env, `python` is the env's interpreter on every OS; outside conda on macOS or Linux, use `python3`.

**The light env.** No session tool needs torch, Whisper or an enhancement model: the heavy imports are lazy (inside the functions that decode or enhance). `tests/test_light_env.py` imports every session script and the package modules they use, and runs each script's `--help`, in a fresh interpreter in which torch, torchaudio, whisper, transformers, speechbrain, peft, DeepFilterNet, pyroomacoustics, nara_wpe, pystoi, pesq, jiwer, accelerate, numba and matplotlib are blocked; it also checks `environment-session.yml` against that list. With the same block, the session test files (`test_session_pool.py`, `test_session_run.py`, `test_ingest.py`, `test_postsession.py`, `test_score_manifest.py`, `test_mix_real_noise.py`, `test_bench.py`, `test_get_audio.py`) pass, so they can be run in `uwse-session`. On Linux, playback through sounddevice also needs the PortAudio library (`sudo apt install libportaudio2`); the macOS and Windows wheels bundle it.

**macOS.** Status as of 2026-12-01, worked out from the package metadata, not yet tried on a Mac:

- Apple Silicon on macOS 14 (Sonoma) or later: `environment-mac.yml` installs torch 2.14.1 and torchaudio 2.11.1 from PyPI; their macOS arm64 wheels include the MPS backend. PyPI publishes these versions for macOS only as `macosx_14_0_arm64` wheels, so on macOS 13 or earlier the env creation fails with "No matching distribution found for torch==2.14.1"; use `uwse-session` there, as on an Intel Mac. The pure-Python packages (openai-whisper, transformers, peft, speechbrain, nara_wpe, pystoi, jiwer, deepfilternet) install anywhere. openai-whisper's `triton` dependency is Linux-only and is skipped.
- Intel Macs: PyTorch publishes no macOS x86_64 wheels after 2.2, so the full env does not install. Use `uwse-session` there, and score on the Windows CUDA machine.
- Compiled packages: `pesq` 0.0.4 is published on PyPI only as a source package, with no wheels for any platform, so pip always compiles it (on Windows too). On a Mac, install the Xcode command line tools (`xcode-select --install`) before `conda env create -f environment-mac.yml`, or the env creation fails at `pesq`. `deepfilterlib` 0.5.6 (`cp310-macosx_11_0_arm64`) and `pyroomacoustics` 0.10.1 (`cp310-macosx_10_9_universal2`) have macOS wheels on PyPI, so no Rust toolchain is needed. If `deepfilterlib` cannot be installed anyway, remove its two lines from `environment-mac.yml`: only the C2 (`dfn3`) adapter needs it, and the adapter registry disables an adapter whose import fails.
- Decoding: `WhisperASR(device="mps")` (scripts: `--device mps`) loads Whisper on the CPU, stores its sparse `alignment_heads` buffer dense (it is used only for word timestamps, which the protocol never requests) and moves it to MPS. MPS and CPU decode in fp32, much more slowly than CUDA, and can differ slightly from the CUDA fp16 transcripts of the frozen protocol. MPS is never chosen automatically: with no `--device`, the code picks CUDA if available, else CPU. The enhancers on MPS are untested.
- `record_daisy.py` runs on macOS (the Daisy port is `/dev/cu.usbmodem…`; `--board` finds it by USB serial through pyserial, and `--list-ports` lists the ports). It does not run on Windows. macOS cannot enlarge the pipe that buffers the serial stream (Linux sets it to 1 MB), so a Mac capture machine is more sensitive to stalls; check `dropped` in every sidecar.
- Long jobs: on macOS or Linux run them detached with `nohup <command> > /tmp/<name>.log 2>&1 &` (or in `tmux`), and follow them with `tail -f /tmp/<name>.log`. The PowerShell `Start-Process` recipe in §5 is for Windows.

Optional packages that are not in the env:

- ESPnet and espnet_model_zoo, needed by the `tfgridnet_urgent25` adapter. Without them the adapter raises an ImportError that includes the pip command.
- NeMo, needed by `ParakeetASR`.

Pretrained checkpoints download on first use. SpeechBrain models go to `pretrained_models/`; DeepFilterNet weights go to its own cache in `%LOCALAPPDATA%\DeepFilterNet`; Whisper models go to the Whisper cache. `runs/`, `pretrained_models/`, `tmp/`, `data/*`, audio files and `*.pt` are git-ignored.

Never write anything under `/datasets/`. The scripts that write data (`make_rir_bank.py`, `train.py`, `fetch_librispeech.py`, `smoke_e2e.py`) refuse to write there.

## 2. Package map

| Module | What it does | RESEARCH_PLAN section (docs/history) |
|---|---|---|
| `uwse/audio.py` | Load, save, resample, RMS/dB, fades | shared |
| `uwse/uwsim/reflection.py` | Plane-wave reflection coefficients: fluid–solid half-space (Brekhovskikh), fluid–fluid, pressure-release surface; `Boundary` presets | §4.2 rows 4–5 |
| `uwse/uwsim/geometry.py` | `Pool` with a linearly sloped floor; Avery and MAAS presets; waveguide cutoff c/(4H) | §4.2 rows 3, 9, 13; §6.3 |
| `uwse/uwsim/ism.py` | Signed image-source model; exact tilted-floor images up to order 2; frequency-domain or sinc rendering | §4.1, §4.2 rows 3–6 |
| `uwse/uwsim/physics.py` | Marczak sound speed, salinity correction, Francois–Garrison absorption, Minnaert frequency, octave bands | §4.2 rows 1, 2, 9, 16 |
| `uwse/uwsim/tail.py` | Octave filterbank, stochastic late tail and its splice onto the ISM, time scaling (1+ε), per-band IR perturbation | §4.2 rows 7, 14 |
| `uwse/uwsim/lowband.py` | LR4 crossover, low-band splice, shoebox modal sum | §4.2 rows 8, 9 |
| `uwse/uwsim/chain.py` | Transducer chain: drive LPF, Hammerstein projector, directivity, hydrophone FIR, preamp HPF, ADC | §4.2 rows 10–12, 19, 20 |
| `uwse/uwsim/noise.py` | Noise bank (manifest and split rules), bubble noise, VAD, band-limited SNR mixing | §4.2 rows 15–18; §5.2 |
| `uwse/uwsim/config.py` | `SimConfig` tree, which mirrors `configs/uwsim_v0.yaml` | §4.2 |
| `uwse/uwsim/simulate.py` | Scene sampling, RIR rendering, full chain to (noisy, R1, R0) | §4.1, §4.2, §8.2 |
| `uwse/uwsim/dataset.py` | `RIRBank` (npz shards) and `UWSimPairs` (on-the-fly training pairs) | §5.3 |
| `uwse/irtools/ess.py` | Exponential sine sweep, deconvolution, harmonic IRs, Hammerstein kernels, sweep drift estimation and correction, sweep averaging | §6.4 steps 4–5 |
| `uwse/irtools/analysis.py` | Lundeby, Schroeder EDC, EDT/T20/T30, two-slope fit, DRR, C50, arrivals, 1/3-octave distance | §4.3 step 2, §4.4 |
| `uwse/irtools/soundspeed.py` | Time-of-flight fit of c and comparison with Marczak | §4.3 step 3, §6.9 |
| `uwse/evaluation/align.py` | Canonical sync chirp, chirp detection, drift, fine lag, utterance cuts, `layout_from_timing` | §6.5 |
| `uwse/evaluation/normalize.py` | R0-VAD speech-active RMS normalization to −26 dBFS | §8.3 |
| `uwse/evaluation/asr.py` | Whisper protocol, text normalization, corpus WER (S/D/I), hallucination flags, transcript cache | §8.1, §8.3 |
| `uwse/evaluation/metrics.py` | Band-limited ESTOI/STOI, PESQ-WB, SI-SDR, CI-SDR at 16 kHz | §8.1, §8.2 |
| `uwse/evaluation/nospeech_gate.py` | No-speech gate (C8g): per-30 s-window Whisper p_ns, drop segments starting in a window with p_ns ≥ 0.05 | FINDINGS "No-speech gate" |
| `uwse/evaluation/stats.py` | Cluster bootstrap, paired CIs, TOST, Holm, MAPSSWE, Kendall τ | §8.5 |
| `uwse/adapters/` | `SEAdapter` registry; identity (C0), wpe1/wpe4, metricganplus, sepformer_wham16k/whamr, dfn3, tfgridnet_urgent25, kiel_unet (C10); `lora.py` (peft LoRA plus LoRA-GRU) | §7.1–7.3 |
| `uwse/train/` | Model-agnostic loop (`fit`/`train`) and datasets for C2/C7/C9 (`SimPairsDataset`, `InAirPairs`, `ReplayPairs`); Whisper-LoRA (C8) | §7.2–7.4 |
| `uwse/bench/schema.py`, `librispeech.py`, `splits.py` | Metadata schema (bench splits include `v0-pilot`, the pool-plan pilot sentences; `block_order` includes `"none"` for blocks played once), LibriSpeech manifests and v0/v1/pilot selection, split guards | §5.1, §5.4, §6.8 |
| `uwse/bench/playlist.py` | Chirp-framed playback blocks; the pool-plan programs (pilot, speech, anchor, bubble; no thruster state); the legacy ABBA thruster schedule and playback budget (frozen v0_s1 only) | §6.5, §6.6 |
| `uwse/bench/session.py` | Session plan (`build_pool_plan`: dry run, chain reference, pilot, per-distance noise/sweeps/speech/anchor, optional bubble pass (off by default since 2026-12-01: no air pump); position labels `p1`, `p0p5`, `p3bub`), channel maps, redo file names (`_r<k>`), Daisy command lines, import arguments, drive and source-level estimate (tone-based, peak drive V), paths stored relative to the project root | §6.4–6.6, §6.8 |
| `uwse/bench/ingest.py` | Import of one recorder file: chirp sync on the hydrophone channel, per-block drift correction, utterance cuts, `align.jsonl` (rows replaced by utt_id on re-import) | §6.5 |
| `uwse/bench/postsession.py`, `snr.py` | Same-day sweep and noise analysis of a session; per-utterance SNR of pool takes | §4.3, §4.4, §5.2, §6.4, §6.8 |
| `scripts/make_rir_bank.py` | Pre-renders the RIR bank | §5.3 |
| `scripts/make_playlists.py`, `scripts/fetch_librispeech.py` | Builds the bench (`--plan pool` for the 2026-11-19 pool plan, into `data/bench/v1`; `--plan legacy` is the thruster plan of the frozen v0_s1 and refuses to overwrite `v0_s1`/`v0_pilot`); downloads LibriSpeech | §5.1, §6.5 |
| `scripts/make_session_audio.py` | Writes the played files of a bench block by block: programs (split at `--max-take-min`, default 35), `sweeps.wav`, `tone_1k.wav`, `programs.json` | §6.4, §6.5 |
| `scripts/get_audio.py` | Cross-platform: checks LibriSpeech dev-clean/test-clean (prints the download commands, or `--download`), builds `data/bench/v1` if `session/speech.wav` is missing (never over a partial bench), and checks the six session WAVs against their SHA-256 (`POOL_RECORDING/AUDIO_FILES.md`) | §6.5 |
| `scripts/run_session.py` | Session CLI: `plan` (run sheet, utterance lists, Daisy lines), `levels`, `tone`, `take` (streamed playback, metadata log), `daisy-cmds`, `verify`, `check` (QC on the Daisy hydrophone files; idempotent `import_cmds.txt`; `--run-import`) | §6.2–6.8 |
| `scripts/record_daisy.py` | Records one Daisy board (2 hydrophones, 96 kHz / 24-bit) on the capture machine (Linux or macOS, not Windows); finds the board by USB serial (`/dev/serial/by-id` on Linux, pyserial's port list on macOS), `--list-ports`; never overwrites a file or sidecar | §6.5 |
| `scripts/import_recording.py` | Imports one recorder file of a take into cuts and `align.jsonl` (`--played <program>` for pool-plan benches) | §6.5 |
| `scripts/analyze_session.py` | Same-day sweep and noise analysis of a session directory (`all`), into `<session>/analysis/` | §4.3, §6.4 |
| `scripts/pilot_wer.py` | Pilot C0 WER and the pre-registered quiet / added-noise decision (writes its json once); `--role chainref` for the chain-reference WER | PROTOCOL.md |
| `scripts/mix_real_noise.py` | Added-noise conditions: real pool noise (and, if an optional bubble pass is recorded, bubble noise) mixed into the real cuts at 0 and 5 dB SNR (deterministic offsets), C0/C8 rows rebuilt on the noisy wavs | PROTOCOL.md |
| `scripts/score_session.py` | One command after a session: `score.py` with the frozen settings per condition and distance, C8 sha256 check, 10000 / 2000 bootstrap runs, enhancers via `enhance_cuts.py` | §8, PROTOCOL.md |
| `scripts/make_paper_numbers.py` | LaTeX macros (`paper/results_real.tex`) and the real-data figure (`paper/fig_real.pdf`; needs matplotlib, so `--fig-only` from base anaconda) from a `score_session.py` output | PROTOCOL.md |
| `scripts/train.py` | Training CLI driven by `configs/*.yaml` | §7.3, §7.4 |
| `scripts/measure_snr.py` | Per-utterance SNR of imported takes (written for the thruster plan; in the pool plan every cut is thruster-off and the noise is the `p<d>_noise` take): speech from the thruster-off cut, noise from the noise-only take in the same state, 500–8000 / 50–8000 Hz and octaves, anchor level-drift flag (method signed off 2026-11-08) | §6.8 |
| `scripts/make_score_manifest.py` | `score.py` manifest from `align.jsonl`: aligned R0 cuts (block utterance + fine lag) for `--level-normalize`, C0/C8/SE rows with speaker, sex and SNR | §6.5, §8.3 |
| `scripts/score.py` | Scoring CLI: WER, metrics, bootstrap summary and paired comparisons; frozen-protocol defaults (guarded decode, `--asr-lora` for C8, substitution flag, paired-unflagged WER); SNR over 500–8000 and 50–8000 Hz; WER by speaker sex (`by_sex.csv`/`.md`); `--snr` joins `measure_snr.py` output | §8 |
| `scripts/make_nonspeech_set.py`, `scripts/eval_nonspeech.py` | Simulated non-speech set (`configs/nonspeech_v0.yaml`); C8 vs C8g invented-word rate on it | FINDINGS "No-speech gate" |
| `scripts/enhance_cuts.py` | Runs the SE front ends on real cuts (score.py manifest or wav list) for the secondary comparisons | §8 |
| `scripts/smoke_e2e.py` | End-to-end smoke test | — |

Conventions that cross module boundaries:

- **Sync chirp.** The sync chirp is defined once, in `uwse.evaluation.align.lfm_chirp`: linear FM from f_lo to 8 kHz over 0.25 s, a continuous Tukey(0.1) window, and −20 dBFS peak. `uwse.bench.playlist` imports it, so the chirp that is played and the matched-filter template are the same function. Use `align.layout_from_timing(timing_json)` to turn a bench timing JSON into the alignment layout.
- **Target alignment.** R1 and R0 targets are aligned to the geometric direct arrival, range/c, in both uwsim and the C7 in-air pairs. Peak picking is used only for measured IRs (C9 replay).
- **Amplitude convention.** The ISM and the modal low band both write image amplitudes as R/r, pressure re 1 m.
- **Session channel maps.** `configs/session_channels_v1.json` is the pool-plan map (2026-11-19): the interface only plays, Daisy A records ch0/ch1, Daisy B ch2/ch3, and ch0 is scored. `session_channels_v0.json` (with a loopback) and `session_channels_s1.json` belong to the retired thruster plan.
- **Adapter checkpoints.** For LoRA runs, call `adapter.trainable_params("lora")` before `load_checkpoint`. The base `load_checkpoint` raises if a checkpoint contains LoRA keys that the model lacks, and warns about any other key mismatch.

## 3. Tests

Run the tests from the project root:

```powershell
& "C:\Users\ryota\anaconda3\envs\uwse\python.exe" -m pytest -q                    # default: fast, CPU, offline
& "C:\Users\ryota\anaconda3\envs\uwse\python.exe" -m pytest -q -m slow            # long-running checks
& "C:\Users\ryota\anaconda3\envs\uwse\python.exe" -m pytest -q -m network         # downloads checkpoints (run one file at a time; RAM)
& "C:\Users\ryota\anaconda3\envs\uwse\python.exe" -m pytest -q -m gpu             # needs CUDA
```

The default run deselects anything marked `slow`, `network` or `gpu`; this is set in `pyproject.toml`. Each module has a builder test file and a reviewer test file (`test_*_review.py`). `tests/test_integration.py` covers the cross-module contracts listed above. The pool-plan session tooling is covered by `tests/test_session_pool.py` (about 110 s, mostly the import test's drift correction); `tests/test_get_audio.py` covers the hash check of `get_audio.py` and the serial-port discovery of `record_daisy.py`, and `tests/test_light_env.py` checks that the session tools run without torch (§1). On macOS or Linux, with the env activated, the same runs are `python -m pytest -q` (and `-m slow`, and so on). The post-session scripts are covered by `tests/test_pilot_wer.py`, `tests/test_mix_real_noise.py` and `tests/test_make_paper_numbers.py`; the figure test is skipped in `uwse`, which has no matplotlib.

## 4. Smoke test

```powershell
& "C:\Users\ryota\anaconda3\envs\uwse\python.exe" scripts/smoke_e2e.py --out runs/smoke
```

The script does the following:

1. Synthesizes a 4 s speech-like signal: a harmonic source with moving formants and pauses.
2. Samples one Avery-pool scene from `configs/uwsim_v0.yaml`.
3. Simulates the noisy signal and the R1/R0 targets at both 16 kHz and 48 kHz.
4. Runs the identity, wpe1, metricganplus and dfn3 adapters. An adapter whose checkpoint cannot be downloaded is reported and skipped.
5. Scores ESTOI, SI-SDR, CI-SDR and PESQ-WB against R1 at 16 kHz and prints a table.
6. Writes WAVs and `results.json` to `runs/smoke/`.

The input is not speech, so the numbers only show that the pipeline runs. With a near-surface source at long range, the direct path and the surface image nearly cancel (Lloyd's mirror). The noisy signal is then almost orthogonal to the direct-path-aligned R1, so SI-SDR of the noisy input is around −45 dB. That is expected; CI-SDR (512-tap filter) is the meaningful number there.

The training smoke test (the W4 throughput measurement) runs about 20 steps on synthetic pairs and writes its throughput and peak GPU memory to `runs/<run_name>_smoke/summary.json`:

```powershell
& "C:\Users\ryota\anaconda3\envs\uwse\python.exe" scripts/train.py --config configs/c2_dfn3.yaml --smoke
& "C:\Users\ryota\anaconda3\envs\uwse\python.exe" scripts/train.py --config configs/c10_kiel_unet.yaml --smoke
```

The first measurement was made on 2026-10-28 on the RTX 4070 Laptop GPU, with synthetic pairs, 20 steps, 64 s of audio per step and fp32. It does not include the cost of uwsim data generation.

| Config | Audio-s per wall-s | Audio-s per compute-s (steady) | Peak GPU memory | Time for 50k steps |
|---|---|---|---|---|
| c10_kiel_unet (16 kHz, batch 16 × 4 s) | 206 | 1318 | 3.25 GB | about 4.3 h |
| c2_dfn3 (48 kHz, 4 × 4 s, accum 4) | 47 | 71 | 0.95 GB | about 19 h |

## 5. Training

Each condition has a YAML file in `configs/`: `c2_dfn3`, `c2_metricganplus`, `c7_inair_dfn3`, `c8_whisper_lora`, `c9_replay_dfn3` and `c10_kiel_unet`. C3 (LoRA) is `c2_dfn3` with overrides; the exact command is in that file's header. Settings can be overridden with `--set key=value`, which is repeatable and parsed as YAML. Use `--dry-run` to print the resolved config.

Long jobs follow the project convention: start them in a detached, minimized PowerShell window and tee the output to `$env:TEMP\<name>.log`.

```powershell
Start-Process powershell -ArgumentList @(
    '-NoExit','-Command',
    "Set-Location 'C:\Users\ryota\Documents\repos\robosub-ee-research\research\uw_speech_enhancement'; & 'C:\Users\ryota\anaconda3\shell\condabin\conda-hook.ps1'; conda activate uwse; python scripts/train.py --config configs/c2_dfn3.yaml *>&1 | Tee-Object -FilePath `"$env:TEMP\c2_dfn3.log`""
) -WindowStyle Minimized
```

To follow the log, run `Get-Content $env:TEMP\c2_dfn3.log -Wait`. To stop the job, close the window or use `Stop-Process -Id <pid>`.

Runs write to `runs/<run_name>/`:

- `last.pt` and `last_state.pt`, used for exact resume. Relaunching the same command resumes the run, and a run that has already early-stopped stays stopped.
- `best.pt`
- `train_log.jsonl`
- `config.json`
- `summary.json`

Generating the RIR bank takes about 0.3–3 s per RIR on CPU, single process. Launch it the same way:

```powershell
python scripts/make_rir_bank.py --n 20000 --out data/rirs/uwsim_v0 --config configs/uwsim_v0.yaml --resume
```

RAM on the laptop is tight, so run only one heavy process at a time: training, RIR generation, or a network test.

## 6. Uncalibrated placeholders (replace from E0–E4, then the §4.3 fit)

`configs/uwsim_v0.yaml` sets `calibrated: false`. Every value below is a textbook prior or a guess until the named experiment produces data.

**E0 (rig bring-up):**

- ADC/codec noise floor: `chain.adc_floor_dbfs = -110`, with ±3 dB jitter.
- Preamp high-pass corner and order: `chain.preamp_hpf_hz = 100`, order 2.
- Received level range: `chain.level_dbfs = [-35, -15]` dBFS. Check the `meta["clipped"]` rate.
- The scored channel. The adapters default to channel 0.

**E1 (hydrophone calibration):**

- Hydrophone FIR per channel: `chain.hydrophone_fir_path = null`, which means a delta.
- Hydrophone tilt randomization: ±2 dB.
- Mount directivity at 4–8 kHz: not modelled.

**E2 (projector chain):**

- Linear chain response h_chain, the R1 target: `chain.h1_path = null`, a delta.
- Hammerstein kernels: `h2_path` and `h3_path` are null, which means zero.
- Projector directivity: `directivity_path = null`. The default is a piston with `piston_radius_m = 0.117`, applied once at the direct-path angle.
- Drive range: `drive_level_db = [-10, 0]`.
- The usable band, f_lo:
  - `target.f_lo = 500` Hz
  - `noise.band` lower edge 500 Hz
  - the `--f-lo` default in `make_playlists.py`
  - `DEFAULT_F_LO` in `evaluation.align` and `evaluation.metrics`
- The chirp peak level of −20 dBFS.
- The C7 and C9 `chain_fir`. Until it is set, these conditions train toward R0 rather than R1.

**E3 (pool channel):**

- Per-octave T60 and its scale: `acoustics.t60_bands` (1.0 s at 125 Hz down to 0.4 s at 8 kHz), `t60_scale = [0.7, 1.3]`, `t60_two_slope = null`.
- Wall and floor boundary priors (`pool.walls` and `pool.floor`):
  - `cp` 3500–5500 m/s
  - `cs` 2000–3000 m/s
  - `rho` 2200–2500 kg/m³
  - `eta` 0.01–0.05
  - the `CONCRETE_UNCALIBRATED` and `TILE_UNCALIBRATED` presets
- Surface reflection coefficient `surface_R = [-1, -0.9]`.
- The Avery depth profile: which end is deep, and the 3.35–4.27 m values.
- `dim_jitter` and `slope_jitter`.
- Sound speed: `temperature_c = 26` and `c_jitter`. The TOF-slope fit replaces these.
- Per-band IR perturbation SD `ir_perturb_db = 0` (σ_rep, sweep to sweep) and time-scale bound `eps_max = 1e-3`.
- Modal low-band damping, the `modal_rir` default T60 of 1.0 s and 0.8 s at 250 and 500 Hz. Measured low-band IRs replace these for calibrated scenes.
- Early/late split `t_e = [0.03, 0.05]` s and crossover floor `f_x_min = 500` Hz.
- C7 in-air T60 range of 0.25–1.0 s; this should come from measured pool T60s.

**E4 (noise bank) and the E6 SNR pilot:**

- Measured SNR range: `noise.snr_measured = [0, 15]` dB, widened by ±10 dB and clipped to [−10, 25].
- Thruster and ambient probabilities and relative levels: `thruster_prob 0.7`, `ambient_rel_db [-20, -5]`.
- Bubble rate, radius and level.
- `recorded_bubbles_prob = 0`.
- Until a bank exists, `simulate` falls back to synthetic coloured noise, which is for smoke tests only.

**Frozen on v0-dev (§5.4), not from E0–E4:**

- Evaluation VAD settings.
- Fine-lag peak-to-sidelobe ratio (PSR) threshold of 6 dB and the 1 ms main lobe.
- Chirp PSR QC threshold.
- Hallucination thresholds.

## 7. Known limitations

**Simulator:**

- Reflection coefficients are frequency-independent plane-wave values, with no spherical-wave or head-wave correction.
- One boundary material is shared by all four walls.
- The surface R is a constant real scalar, with no ripple.
- Exact tilted-floor images go up to order 2. Higher orders use the mean depth and get no validity check.
- The modal low band is a flat box at the mean depth.
- There is a single receive channel; the 4-element array is not simulated.
- Directivity is applied at the direct-path angle only.
- Recorded bubble noise is not used yet.
- Rendering is about 0.3–3 s per RIR, so use `RIRBank` for training.

**Target definition:**

- **Target gain: `"rms"` (decided 2026-11-01).** The literal §8.2 least-squares fit is still available as `"ls"`, and both gains are recorded in `meta` either way.
  - What `"rms"` does: it scales R1 and R0 so their speech-active RMS matches the received speech.
  - The LS gain and the RMS gain differ by a factor ρ, the correlation between target and received speech on the active samples: g_ls = ρ · q.
  - In a reverberant pool ρ is low, because the late reverb dominates the received energy and does not correlate with the direct-plus-early target.
  - Measured on 60 random `uwsim_v0` training scenes (`sample_scene` seeds 1000–1059, 6 s of a test-clean utterance each, ratio of the two `meta` gains; range median 11 m, p10–p90 4.7–19 m):
    - ρ for R1 had median 0.24, p10 −0.03 and minimum −0.29.
    - ρ was below 0.5 in 87% of scenes and negative in 13%. R0 was the same: median 0.25, negative in 13%.
  - With `"ls"`, a typical target would therefore sit about 12 dB below the input. In one scene in eight it would also be polarity-inverted, which happens near Lloyd's-mirror nulls and with weak direct paths.
  - For a level-sensitive training loss, that means learning a range-dependent attenuation and sign that carry no speech information.
  - `"rms"` keeps every target at the input level and sign. Scale-invariant metrics (SI-SDR, ESTOI, WER) are unaffected by the choice.
  - Note: `"rms"` makes the target louder than the physical direct-plus-early level.
- t_e is measured from the direct arrival (needs the lead's sign-off).
- Targets include the (1+ε) time scaling and the chain's bulk delay.

**Evaluation:**

- Band-limited ESTOI also drops the 1/3-octave bands below f_lo.
- pystoi works at 10 kHz internally, so (E)STOI only covers up to about 4.3 kHz.
- Holm correction is applied across systems on the pooled WER difference only.
- MAPSSWE is a reimplementation that has not been checked against NIST `sc_stats`.
- `ParakeetASR` and Whisper large-v3 have not been run end to end; only the tiny Whisper model has.
- `uwse.evaluation.align` and `uwse.irtools.ess` both define `estimate_drift_ppm` and `correct_drift`, with different signatures: chirp onsets in align, sweep cross-correlation in irtools. Both use the convention that a positive value means the recording clock is fast. Import them from the submodule, not by bare name.

**Adapters:**

- TF-GridNet is untested because ESPnet is not installed.
- SepFormer LoRA covers only the feed-forward Linear layers. The fused attention weights bypass peft.
- The MetricGAN+ discriminator starts from random weights. Call `trainer.warmup()` before training. Its validation loss tracks a moving discriminator, so early stopping should use a fixed metric. Keep `amp: false` for MetricGAN+.
- SepFormer and MetricGAN+ outputs are not level-preserving, so evaluation must level-normalize them.
- The Kiel U-Net is a reconstruction of an unpublished recipe; the choices are documented in `kiel_unet.py`. Its output is band-limited to about 5.8 kHz.

**Training:**

- C7 and C9 differ from C2 in noise composition and level rule, as well as in the room response.
- C8 truncates audio longer than 30 s but keeps the full transcript, so filter the file lists.
- Frozen validation sets are reused by item count only, so change `val_dir` when the config changes.
- Exact resume on GPU needs `train.deterministic: true`.

**Bench:**

- The playback budget in the plan underestimates the total: the correct multiplier is 1.186, giving 3.51 h, not 3.43 h.
- The OpenSLR MD5 values were not verified online.
- The ABBA first state is not counterbalanced across positions.
- Only v0, v1-test and pool-plan (`data/bench/v1`) playlists are generated.
- The playback budget and ABBA notes above apply to the legacy thruster plan only.
- Import is slow: drift-correction resampling takes about 5 s per channel for a ~40 s block, so a 27 min speech take takes several minutes per channel. Run it detached.
- `run_session.py check` routes each take's import (`session.import_subdir`): `p<d>_speech` / `p<d>_anchor` to the session's import dir, `ref_speech` to `chainref/`, `pilot_speech` to `pilot/`, the optional bubble pass (off by default) to `bubble/`, because `make_score_manifest.py` and `score_session.py` take every row of an `align.jsonl`. `import_cmds.txt` holds the latest QC-passing attempt per take x recorder.
- Import memory: `import_recording.py` loads only the cut channels (+ sync), one at a time, as float32 (`ingest.load_channels`), about 2–3 GB peak for a 35 min two-channel 96 kHz take. Run one import at a time.
- Live playback (`run_session.py tone` / `take`) needs `sounddevice` in the env (in `environment.yml` since 2026-11-19).
- No script yet derives h_chain / R1 cuts from the chain-reference sweeps, so the intrusive metrics are skipped on real data.
