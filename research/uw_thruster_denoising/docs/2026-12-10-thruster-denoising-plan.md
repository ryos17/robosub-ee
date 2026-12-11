# Thruster-noise denoising: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, on the 2026-12-09 pool recordings, whether a thruster-trained
TF-GridNet front end or a thruster-trained Whisper LoRA serves Whisper better
than plain Whisper, with DNSMOS, SQUIM, intrusive metrics and WER, and rewrite
the paper around the result.

**Architecture:** One project folder, `research/uw_thruster_denoising/`, holds
the `uwse` library (moved from `uw_speech_enhancement`), a new
`uwse/thruster/` subpackage (alignment, cuts, IRs, noise bank, training pairs,
non-intrusive metrics), scripts, configs, tests and the paper. Data prep and
evaluation run on the Mac or lambda1; training runs on lambda1 in tmux.

**Tech Stack:** Python 3.10, PyTorch (CUDA on lambda1), ESPnet (TF-GridNet
URGENT-25), openai-whisper + transformers/peft (LoRA), torchaudio SQUIM,
`speechmos` (DNSMOS), pesq, pystoi, numpy/scipy/soundfile, pytest.

**Spec:** `research/uw_thruster_denoising/docs/2026-12-10-thruster-denoising-design.md`

## Global Constraints

- Branch `ryota_exp` (from `main`); commit per task; push at the end of each phase.
- Commit messages end with `Claude-Session: https://claude.ai/code/session_01UDgn2kTMAQA19a81tRzZTL`.
- Never write under `/datasets/` (LibriSpeech is read from `/datasets/speech/LibriSpeech` on lambda1).
- Recordings live in `research/uw_thruster_denoising/data/uw_thruster/` (git-ignored); derived data in `data/prepared/`; runs in `runs/` (git-ignored).
- All processing after alignment at 16 kHz.
- Split: train side = blocks 0–3 (sentence idx 0–34, source time < 288.3 s); test side = blocks 4–7 (idx 35–67). No test-side audio reaches training or checkpoint selection.
- Training SNR range: U(−15, +5) dB, speech-band 300 Hz–8 kHz, speech-active.
- Clean target keeps the pool reverberation (source ⊛ measured IR).
- Systems: S0 Whisper large-v3; S1 zero-shot `kohei0209/tfgridnet_urgent25` → Whisper; S2 fine-tuned TF-GridNet → Whisper; S3 Whisper large-v3 + LoRA (r 8, alpha 32, q/v proj).
- WER: Whisper large-v3, English, the repo's `DecodeConfig` defaults and Whisper text normalizer, corpus WER.
- Statistics: `uwse.evaluation.stats` cluster bootstrap, clusters = sentence idx, 10 000 resamples, 95%.
- lambda1 tmux names: `{gpu}_uwthr_<what>` / `cpu_uwthr_<what>`; no output redirection; never kill `claude_*`/`codex_*`.
- Each phase is one small workflow (≤ 8 agents) and ends with a report to the user.

## File structure (after Phase 1)

```
research/uw_thruster_denoising/
  README.md                      project overview, how to reproduce
  pyproject.toml, environment.yml, environment-mac.yml
  uwse/                          library (moved); pool-plan modules removed
    thruster/
      layout.py                  source sentence/chirp table, split sides
      align.py                   chirp-based per-block offset + drift, sentence cuts
      irs.py                     regularized deconvolution IR estimate + fit error
      noisebank.py               noise-only segments from train-side gaps
      pairs.py                   ThrusterPairs dataset (reverberant target)
      nonintrusive.py            DNSMOS + SQUIM wrappers
    adapters/tfgridnet.py        + trainable forward for S2
  scripts/
    prepare.py                   recordings -> data/prepared/{cuts,irs,noise}
    train.py                     (moved) + data.kind "thruster"
    evaluate.py                  systems x test items -> outputs, transcripts, metrics.jsonl
    make_results.py              metrics.jsonl -> paper/results.tex + figures
    thruster_hold.py, ...        (existing session helpers)
  configs/s2_tfgridnet_thruster.yaml, s3_whisper_lora_thruster.yaml
  tests/                         kept library tests + new thruster tests
  paper/oceans2027_abstract.tex, oceans2027_full.tex, results.tex
  docs/                          design, plan, session notes
```

---

## Phase 1 — Restructure and environments

### Task 1.1: Move the library into the new project and delete the old pool plan

**Files:**
- Move: `research/uw_speech_enhancement/{uwse,tests,configs,pyproject.toml,environment.yml,environment-mac.yml}` → `research/uw_thruster_denoising/`
- Move: `research/uw_speech_enhancement/scripts/{train.py,average_lora.py,fetch_librispeech.py}` → `research/uw_thruster_denoising/scripts/`
- Delete: the rest of `research/uw_speech_enhancement/` (POOL_RECORDING, PROTOCOL, docs, paper, session/bench scripts), `uwse/bench/{session,ingest,postsession,playlist}.py` and every test that only covers deleted code.
- Keep (library used later): `uwse/{audio.py,evaluation/,adapters/,train/,uwsim/noise.py}`; delete the rest of `uwse/uwsim/` and `uwse/irtools/` only if `grep -r` shows no import from kept code.

- [ ] **Step 1:** `git mv` the kept files; `git rm -r` the deleted ones.
- [ ] **Step 2:** `grep -rn "uwse\.\(bench\|uwsim\|irtools\)" research/uw_thruster_denoising` — resolve every import of a deleted module (delete the importer if it is dead, otherwise keep the module).
- [ ] **Step 3:** Run `cd research/uw_thruster_denoising && python -m pytest -q -x` (Mac, `uwse` env or `uwse-session` + torch). Expected: all remaining tests pass.
- [ ] **Step 4:** Update `research/README.md` (one entry for this project) and `.gitignore` (`data/*`, `runs/`, `pretrained_models/`).
- [ ] **Step 5:** Commit `restructure: move uwse into uw_thruster_denoising, drop the old pool plan`.

### Task 1.2: lambda1 checkout, data and environment

- [ ] **Step 1:** On lambda1: `git clone git@github.com:ryos17/robosub-ee.git ~/robosub-ee && cd ~/robosub-ee && git checkout ryota_exp`.
- [ ] **Step 2 (Mac):** `rsync -a research/uw_thruster_denoising/data/uw_thruster/ lambda1:~/robosub-ee/research/uw_thruster_denoising/data/uw_thruster/` (run in tmux `cpu_uwthr_sync`).
- [ ] **Step 3:** `conda env create -f environment.yml -n uwse` then `pip install espnet espnet_model_zoo speechmos` in tmux `cpu_uwthr_env`.
- [ ] **Step 4: verify:**
  ```bash
  python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  python -c "import torchaudio;from torchaudio.pipelines import SQUIM_OBJECTIVE,SQUIM_SUBJECTIVE;SQUIM_OBJECTIVE.get_model();SQUIM_SUBJECTIVE.get_model();print('squim ok')"
  python -c "from speechmos import dnsmos;import numpy as np;print(dnsmos.run(np.random.randn(48000)*0.01, sr=16000))"
  python -c "from uwse.adapters import build;a=build('tfgridnet_urgent25',device='cuda');a.load_pretrained();import torch;print(a.enhance(torch.randn(32000)*0.01).shape)"
  python -m pytest -q
  ```
  Expected: `True NVIDIA RTX 6000 Ada Generation`, `squim ok`, a dict with `ovrl_mos`, `torch.Size([32000])`, tests pass.
- [ ] **Step 5:** Commit any env-file fixes; push. **Report Phase 1.**

---

## Phase 2 — Data preparation (`uwse/thruster/`)

### Task 2.1: Source layout and split

**Files:** Create `uwse/thruster/__init__.py`, `uwse/thruster/layout.py`; Test `tests/test_thruster_layout.py`

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class Sentence: idx: int; block: int; start_s: float; end_s: float; item_id: str; text: str
@dataclass(frozen=True)
class SourceLayout:
    fs: int; duration_s: float; sentences: tuple[Sentence, ...]; chirps_s: tuple[float, ...]  # 16 onsets
    def block_chirps(self, b: int) -> tuple[float, float]   # (chirps_s[2b], chirps_s[2b+1])
    def side(self, idx: int) -> str                          # "train" if block <= 3 else "test"
def load_layout(json_path: str) -> SourceLayout
TRAIN_BLOCKS = (0, 1, 2, 3); TEST_BLOCKS = (4, 5, 6, 7)
```

- [ ] **Step 1: failing test**
```python
from uwse.thruster.layout import load_layout
SRC = "data/uw_thruster/source/speech_10min.json"
def test_layout_counts_and_split():
    L = load_layout(SRC)
    assert len(L.sentences) == 68 and len(L.chirps_s) == 16
    assert [s.idx for s in L.sentences if L.side(s.idx) == "train"] == list(range(35))
    assert L.block_chirps(4) == (L.chirps_s[8], L.chirps_s[9])
    for s in L.sentences:
        c1, c2 = L.block_chirps(s.block)
        assert c1 < s.start_s < s.end_s < c2
```
(skip with `pytest.mark.skipif(not os.path.exists(SRC))`.)
- [ ] **Step 2:** run, expect ImportError.
- [ ] **Step 3:** implement `load_layout` from the JSON: block number = order of first appearance of `block` names; `chirps_s` from `alignment_chirps_s`.
- [ ] **Step 4:** run, expect PASS. **Step 5:** commit.

### Task 2.2: Chirp alignment, drift, sentence cuts

**Files:** Create `uwse/thruster/align.py`; Test `tests/test_thruster_align.py`

**Interfaces:**
- Consumes: `SourceLayout`; `uwse.evaluation.align.correct_drift(x, drift_ppm, anchor, n_out)`, `fine_lag`.
- Produces:
```python
@dataclass
class BlockAlign: block: int; t1_s: float; t2_s: float; drift_ppm: float; psr_db: float  # take time of the block's chirps
def align_take(take: np.ndarray, fs_take: int, source: np.ndarray, fs_src: int,
               layout: SourceLayout, coarse_offset_s: float) -> list[BlockAlign]
def cut_sentences(take: np.ndarray, fs_take: int, aligns: list[BlockAlign], layout: SourceLayout,
                  fs_out: int = 16000, pad_s: float = 0.25) -> dict[int, np.ndarray]   # idx -> 16 kHz cut
```
Method: for block b, take the source chirp `source[c:c+0.25 s]` (48 kHz) as the template; matched-filter the take (resampled to 48 kHz, channel mean for detection) inside ±0.5 s of `coarse_offset_s + c`; parabolic peak → `t1`, `t2`. `drift_ppm = ((t2 - t1)/(c2 - c1) - 1)·1e6`. A sentence's take interval is `t1 + (τ - c1)·(1 + drift)`; cut with `pad_s` each side after `correct_drift` of the block, resample to 16 kHz. `coarse_offset_s` comes from `takes.json` (`speech_start_s`).

- [ ] **Step 1: failing test** (synthetic): build a source with two 0.25 s LFM chirps 10 s apart and noise-like speech between; make a "take" = source delayed by 1.234 s, resampled by +170 ppm, at 96 kHz, plus white noise at −10 dB; assert `align_take` recovers `t1` within 0.1 ms and drift within 5 ppm, and that a cut correlates > 0.99 with the matching 16 kHz source segment.
- [ ] **Step 2:** run, expect failure. **Step 3:** implement. **Step 4:** PASS.
- [ ] **Step 5: real check** (script cell in the test file, skipped without data): for L2 (noisiest) every block's chirp PSR > 10 dB and drift within 100–300 ppm; print a table. **Step 6:** commit.

### Task 2.3: Pool impulse responses

**Files:** Create `uwse/thruster/irs.py`; Test `tests/test_thruster_irs.py`

**Produces:**
```python
def estimate_ir(x: np.ndarray, y: np.ndarray, fs: int, n_taps: int, reg: float = 1e-3, pre_s: float = 0.01) -> np.ndarray
    # H = conj(X)·Y / (|X|^2 + reg·mean|X|^2), circular-safe zero-padding, keep [-pre_s, n_taps) around 0
def fit_error_db(x, y, h, fs) -> float   # 10 log10(|y - x*h|^2 / |y|^2) over the overlap
```
- [ ] **Step 1: failing test:** random x (white, 5 s, 16 kHz), known h (exp-decaying noise 0.3 s, delay 20 ms), y = x*h + noise at −40 dB; assert `fit_error_db < -30` and the estimated peak index equals the true delay.
- [ ] **Steps 2–4:** fail → implement → pass. **Step 5:** commit.

### Task 2.4: Noise bank from train-side gaps

**Files:** Create `uwse/thruster/noisebank.py`; Test `tests/test_thruster_noisebank.py`

**Produces:**
```python
def gap_intervals(layout: SourceLayout, side: str = "train", trim_s: float = 0.2, chirp_s: float = 0.25) -> list[tuple[float, float]]
    # source-time intervals with no speech and no chirp on the given side, trimmed
def extract_noise(take: np.ndarray, fs_take: int, aligns: list[BlockAlign], layout: SourceLayout,
                  fs_out: int = 16000, side: str = "train", xfade_s: float = 0.01) -> np.ndarray
    # concatenated noise-only audio of one channel
```
Also `preroll_interval(take_offset_s, layout)`: the take's pre-roll before the first chirp, included for a take only when its band level is within 3 dB of that take's gap level (thrusters already running).
- [ ] **Step 1: failing test:** with the real layout, every interval is inside a train block or an inter-block gap before 290 s, no interval overlaps a sentence or a chirp, total ≥ 60 s.
- [ ] **Steps 2–4.** **Step 5:** commit.

### Task 2.5: `scripts/prepare.py`

Writes `data/prepared/`:
- `cuts/{take}/ch{c}/{idx:02d}.wav` (16 kHz, all 68 sentences, 3 takes, 4 channels) and `cuts/index.jsonl` (`take, ch, idx, side, block, text, path, drift_ppm`).
- `irs/ch{c}.wav` (16 kHz, 0.5 s) from the train-side clean take, plus `irs/fit.json` (fit error per channel on train side).
- `noise/{L1,L2}_ch{c}.wav` (train side) and `noise/stats.json` (seconds, level per file).
- `alignment.json` (all `BlockAlign`s).

Also fine-align every noisy cut to its clean-take cut (`fine_lag`, ±20 ms) and store `lag_samples` in the index (the evaluator shifts the reference).

- [ ] **Step 1:** implement with tqdm; `python scripts/prepare.py --data data/uw_thruster --out data/prepared`.
- [ ] **Step 2: verify:** 816 cuts; IR fit error per channel printed (expect < −10 dB); noise ≥ 60 s per file; drift per take consistent across blocks (±20 ppm). Listen-check one L2 cut vs its clean cut (save both to `tmp/`).
- [ ] **Step 3:** commit (code only). **Report Phase 2** with the alignment table, IR fit, noise seconds.

---

## Phase 3 — Evaluation harness, S0 / S1 / ceiling

### Task 3.1: Non-intrusive metrics

**Files:** Create `uwse/thruster/nonintrusive.py`; Test `tests/test_thruster_nonintrusive.py`

**Produces:**
```python
class NonIntrusive:
    def __init__(self, device: str = "cuda", nmr_ref: np.ndarray | None = None)  # nmr_ref: clean non-matching reference for SQUIM subjective
    def __call__(self, wav16k: np.ndarray) -> dict[str, float]
    # keys: dnsmos_sig, dnsmos_bak, dnsmos_ovrl, dnsmos_p808, squim_stoi, squim_pesq, squim_sisdr, squim_mos
```
- [ ] **Step 1: failing test:** clean LibriSpeech-like signal (use a cut of the clean take) scores higher `dnsmos_ovrl` and `squim_pesq` than the same plus white noise at −5 dB.
- [ ] **Steps 2–4** (lambda1, GPU). **Step 5:** commit.

### Task 3.2: `scripts/evaluate.py`

**Interfaces — Consumes:** `cuts/index.jsonl`; `uwse.adapters.build`; `uwse.evaluation.asr.WhisperASR`, `utterance_counts`; `uwse.evaluation.metrics.{pesq_wb, estoi, si_sdr}`; `NonIntrusive`.

CLI: `python scripts/evaluate.py --system {S0,S1,S2,S3,clean} --side test [--ckpt PATH] --out runs/eval`
- Audio systems (S1, S2) write `runs/eval/{system}/{take}/ch{c}/{idx}.wav` (cached; skip existing).
- Each item writes one row to `runs/eval/{system}/metrics.jsonl`: `system, take, ch, idx, block, hyp, ref, errors, n_ref, ` + intrusive (`pesq, estoi, sisdr` against the lag-shifted clean-take cut; NaN for the clean take itself) + non-intrusive keys. S3 rows carry WER fields only. `S0` rows score the unprocessed noisy cuts (they double as the "input" row for the audio metrics).
- Transcripts cached by `(system, take, ch, idx)`.

- [ ] **Step 1:** unit test with a tiny fake index (2 items, identity system) that `evaluate.py` writes the expected keys (Whisper mocked by a stub backend returning the reference).
- [ ] **Step 2:** implement; test passes.
- [ ] **Step 3: run on lambda1** (tmux `0_uwthr_eval`): `--system clean`, `--system S0`, `--system S1`, test side, and the same three on the train side (dev numbers for later checkpoint selection sanity).
- [ ] **Step 4:** quick summary (mean WER per take; mean metrics) printed by `python scripts/make_results.py --summary`. Commit. **Report Phase 3** (S0/S1/ceiling table).

---

## Phase 4 — Training S2 and S3

### Task 4.1: `ThrusterPairs` dataset

**Files:** Create `uwse/thruster/pairs.py`; Test `tests/test_thruster_pairs.py`

**Produces:**
```python
class ThrusterPairs(Dataset):
    def __init__(self, clean_files: list[str], irs: list[np.ndarray], noises: list[np.ndarray], fs: int = 16000, *,
                 n_items: int = 200_000, seed: int = 0, segment_s: float | None = 4.0,
                 snr_range=(-15.0, 5.0), level_dbfs_range=(-35.0, -15.0), ir_stretch: float = 0.02)
    def __getitem__(self, i) -> tuple[Tensor, Tensor, dict]   # (noisy, target, meta) with target = s*h (reverberant)
```
Uses `uwse.uwsim.noise.mix_at_snr(rev, noise, snr, fs, band=(300, 8000))`, `time_stretch_ir`, a common output gain to a random level, peak ≤ 0.99. `meta` holds `path` (for transcripts), `snr_db`, `ir`, `noise`.
- [ ] **Step 1: failing test:** deterministic per index; noisy − target equals the scaled noise; measured band SNR within 0.5 dB of `meta["snr_db"]`; `segment_s=None` returns the whole utterance.
- [ ] **Steps 2–4.** **Step 5:** commit.

### Task 4.2: Trainable TF-GridNet

**Files:** Modify `uwse/adapters/tfgridnet.py`; Test `tests/test_adapters.py` (add)

Add `forward_train(noisy: Tensor) -> Tensor` that runs `enh_model.encoder → separator → decoder` with gradients (replicating `SeparateSpeech`'s input normalization: divide by std, rescale output by the same factor), `loss(noisy, clean) = -si_sdr + 0.5 * multires_stft_l1`, and `trainable_params("full")` returning `enh_model.parameters()`.
- [ ] **Step 1: failing test** (lambda1, GPU): one optimizer step on a fixed noisy/clean pair lowers the loss; `enhance()` and `forward_train()` agree within 1e-3 in eval mode.
- [ ] **Steps 2–4.** **Step 5:** commit.

### Task 4.3: Configs and `train.py` wiring

**Files:** Modify `scripts/train.py` (add `data.kind: thruster` building `ThrusterPairs` from `data/prepared/irs`, `data/prepared/noise`, a LibriSpeech file list); Create `configs/s2_tfgridnet_thruster.yaml`, `configs/s3_whisper_lora_thruster.yaml`.

S2: lr 1e-4, AdamW, warmup 1000, max_steps 30 000, batch 8 × 4 s, amp bf16, eval every 1000 steps on the **real dev set** (train-side L1/L2 cuts vs clean-take cuts, SI-SDR), keep best, patience 8.
S3: copy of `c8_whisper_lora.yaml` with `data.kind: thruster`, whole utterances ≤ 20 s, batch 8, accum 1 (48 GB card), eval every 1000 steps by **real-dev WER**, max_steps 15 000.
- [ ] **Step 1:** `python scripts/train.py --config configs/s2_tfgridnet_thruster.yaml --dry-run` and `--smoke` on lambda1 (both configs). Expected: builds, a few steps run, throughput printed.
- [ ] **Step 2:** commit.

### Task 4.4: Launch

- [ ] tmux `0_uwthr_s2`: `CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config configs/s2_tfgridnet_thruster.yaml`
- [ ] tmux `1_uwthr_s3`: `CUDA_VISIBLE_DEVICES=1 python scripts/train.py --config configs/s3_whisper_lora_thruster.yaml`
- [ ] Show `tmux ls` and attach/capture/kill commands. Watch with a long-interval loop (no polling of the same state). **Report Phase 4** when both finish (best dev SI-SDR / dev WER, steps).

---

## Phase 5 — Evaluate S2/S3, statistics, results

### Task 5.1: Evaluate

- [ ] `python scripts/evaluate.py --system S2 --ckpt runs/s2_tfgridnet_thruster/best.pt --side test` and `--system S3 --ckpt runs/s3_whisper_lora_thruster/best.pt --side test` (tmux `0_uwthr_eval`).

### Task 5.2: `scripts/make_results.py`

**Files:** Create `scripts/make_results.py`; Test `tests/test_make_results.py`

- Per system × take (L1, L2, pooled) and per channel: WER with cluster-bootstrap CI (`cluster_bootstrap_wer`), paired ΔWER vs S0 (`paired_bootstrap_wer`); means + CIs of each audio metric (`cluster_bootstrap_mean`), paired Δ vs input (`paired_bootstrap_mean`).
- Writes `paper/results.tex` (one `\newcommand` per number, e.g. `\WerSzeroLone`), `runs/results/summary.md`, `paper/fig_results.pdf` (WER and DNSMOS OVRL by system and level, 95% CIs).
- [ ] **Step 1: failing test:** synthetic metrics.jsonl → expected macro names and values (WER as percent, 1 decimal).
- [ ] **Steps 2–4.** **Step 5:** run on the real metrics; commit `results.tex`, figure, summary. **Report Phase 5** with the table.

---

## Phase 6 — Paper and documentation

### Task 6.1: Abstract

**Files:** Rewrite `paper/oceans2027_abstract.tex` (IEEEtran conference, ≤ 2 pages, 500–1000 words): problem (AUV self-noise masks hydrophone speech), data (pool, 4 hydrophones, two thruster levels, time split), systems S0–S3, metrics, results from `results.tex` macros only, limitations (one pool, one speaker placement, 33 test sentences). Build with `latexmk`; check 2 pages, no undefined macros, word count ≤ 1000.

### Task 6.2: Full paper

**Files:** Rewrite `paper/oceans2027_full.tex`: introduction, related work (keep verified citations from the old paper's bib that still apply), recording setup, data preparation (alignment, IRs, noise bank), systems and training, evaluation protocol, results (tables per channel and level), discussion, limitations, conclusion. Builds cleanly.

### Task 6.3: READMEs

Rewrite `research/uw_thruster_denoising/README.md` (status line, what the study is, data, how to reproduce Phase 2–5 end to end, results headline) and the `research/README.md` entry. Commit and push. **Report Phase 6.**

---

## Phase 7 — Verification

- [ ] Fresh clone of `ryota_exp` on lambda1 into `~/tmp/uwthr_verify`; link `data/` and `runs/`; `python -m pytest -q`; `python scripts/make_results.py` from the existing `metrics.jsonl`; `diff` the regenerated `paper/results.tex` against the committed one (expect identical); build both PDFs.
- [ ] Adversarial review workflow (≤ 6 agents): leakage audit (does any test-side audio reach training/selection?), metric-correctness audit (alignment of references, sample rates, SQUIM/DNSMOS input ranges), paper-claims audit (every claim backed by a macro / CI). Fix confirmed findings.
- [ ] **Final report.**
