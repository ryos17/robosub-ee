# Methods and reproduction

## What the count table verifies

Run `python3 verify.py` from this directory. The script reads only the adjacent CSV and uses no external packages. It checks the exact column order, unique system/level/channel/sentence keys, complete coverage and consistent positive reference lengths by sentence. Substitutions, deletions and insertions must be nonnegative and sum to the error count. Insertions can push WER above 100%.

The CSV projects the nine header fields from each fresh test item in `runs/eval/*/test/metrics.jsonl`. The source reference strings agreed within each sentence across all conditions when extracted. The public counts allow length checks and aggregation. They cannot independently verify speech alignment, normalization or edit scoring. Original comparisons use the pinned study's `paper/results.tex`.

For each system, corpus WER is 100 times total errors divided by total reference words. Pair by level, channel and sentence before subtracting rates. The off take contributes 92 rows. Four systems each contribute 184 noisy rows. Each omission drops one index across all paired systems and channels, including both levels for All. The output gives remaining words and errors for every omission.

### Uncertainty

The verifier implements the study's NumPy seed-0 PCG64 stream using integer arithmetic. It draws 23 sentence indices with replacement 10,000 times, preserving all channels and both pooled levels together. Each replicate recomputes the corpus ratios and their paired differences. The 2.5th and 97.5th percentiles use linear interpolation. The resulting marginal intervals and adjusted p values agree with the fresh results at printed precision.

The study doubles the smaller fraction of paired draws at or below and at or above zero, capped at one. This approximate test lacks explicit null centering. A zero tail count has finite simulation resolution and is reported as p < .001. Holm adjustment runs separately for the three comparisons against S0 and the three other pairs, each crossed with L1, L2 and All for nine WER tests per family. Treat head-to-head comparisons as exploratory. Separate level tests cannot establish an interaction.

## Recording and adaptation

One stationary series provided one take each at off, L1 and L2. Of 68 scheduled sentences, 58 were complete. Indices 0–34 supplied early acoustic estimates and development material. Indices 35–57 span three contiguous test blocks. Four channels per take give 696 played cuts, 420 early and 276 held out. Mean test speech-active SNR over channels in the 300–8,000 Hz band matched the original at **40.1, 1.7 and −5.4 dB**, respectively, using `snr_db` in the preparation output.

Both fits started from pretrained weights with seed 0 and unchanged study configurations. The shared simulation mixes LibriSpeech with measured impulse responses and thruster noise at 16 kHz, SNR −15 to +5 dB, level −35 to −15 dBFS and impulse-response stretch parameter 0.02. Different exposure, losses and checkpoint selection make this a comparison of complete pipelines.

| Setting | S2 enhancer | S3 recognizer |
|---|---|---|
| Initialization | Same pretrained TF-GridNet as S1, full update | Whisper large-v3, LoRA on query and value projections, rank 8, scale parameter 32, dropout .05 |
| Training | 4 s crops, negative SI-SDR plus 0.5 × multiresolution spectral L1 | Whole utterances up to 20 s, cross-entropy |
| Batch × accumulation, precision, learning rate | 4 × 2, bf16, 0.0001 | 8 × 1, fp16, 0.001 |
| Selection every 1,000 steps | Highest SI-SDR on 280 early cuts | Lowest greedy corpus WER on 70 early cuts with rotating channels |
| Original best / last step | 9,000 / 17,000 | 14,000 / 15,000 |
| Fresh best / last step | 12,000 / 20,000, early stop | 11,000 / 15,000, step limit |

Test decoding uses each selected checkpoint, with S3 adapters merged. Whisper processes whole padded cuts in English with beam size 5 and temperature 0. Both sides of the word comparison use Whisper's English normalizer.

## Full rerun

Use a fresh Linux working copy of `research/uw_thruster_denoising` at [the pinned revision](https://github.com/ryos17/robosub-ee/tree/d3213ddfc5dd6238244ce18e60c48c3f289c504f/research/uw_thruster_denoising). Preserve the original results separately before regeneration. Start with empty generated directories. The evaluator can reuse enhanced audio by path and predictions by model and item even when weights change.

Supply the pool ZIP separately as `uw_thruster.zip` and the three OpenSLR LibriSpeech archives as `train-clean-100.tar.gz`, `train-clean-360.tar.gz` and `dev-clean.tar.gz`. Check the training archives against the distributor's MD5 values as in the rerun. Allow pretrained model downloads. Use Bash, Python 3.10 with development headers, a C compiler, libsndfile, FFmpeg and a CUDA 12.6 compatible driver. The commands pin the main dependencies from the successful environment. Transitive dependencies and downloaded model revisions are not fully locked.

```bash
set -euo pipefail
python3.10 -m venv .venv
source .venv/bin/activate
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=''
python -m pip install -U pip 'setuptools<81' wheel
python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.11.0+cu126 torchaudio==2.11.0+cu126
python -m pip install numpy==2.2.6 Cython==3.3.2
python -m pip install --no-cache-dir --no-build-isolation --no-binary=pesq pesq==0.0.4
python -m pip install torch==2.11.0+cu126 torchaudio==2.11.0+cu126 \
  numpy==2.2.6 'setuptools<81' scipy==1.15.3 soundfile==0.14.0 tqdm==4.70.1 \
  PyYAML==6.0.5 pytest==9.2.0 jiwer==4.0.0 pystoi==0.4.1 matplotlib==3.10.9 \
  openai-whisper==20250625 nara-wpe==0.0.11 peft==0.21.2 transformers==5.20.2 \
  espnet==202511 espnet_model_zoo==0.1.7 speechmos==0.0.1.1 onnxruntime==1.23.2
python -m pip check

echo '9d1d05912a71099c16defd3a6592f336dac02bfd86446faabe1155980112e38e  uw_thruster.zip' | sha256sum -c -
python -m zipfile -e uw_thruster.zip raw
mkdir -p data paper
source_file=$(find "$PWD/raw" -path '*/source/speech_10min.json')
ln -s "${source_file%/source/*}" data/uw_thruster
for subset in train-clean-100 train-clean-360 dev-clean
do
  tar -xzf "$subset.tar.gz" "LibriSpeech/$subset"
done
python scripts/prepare.py --data "$PWD/data/uw_thruster" --out data/prepared
python scripts/librispeech_list.py --root "$PWD/LibriSpeech"
python -m pytest -q --ignore=tests/test_thruster_nonintrusive.py \
  --deselect=tests/test_train_review.py::test_check_not_datasets_windows_drive

run_with_reference() {
  python - "$PWD/LibriSpeech/dev-clean" "$@" <<'PY'
import sys
from uwse.thruster import nonintrusive
nonintrusive.default_nmr_path.__defaults__ = (sys.argv[1],)
if sys.argv[2] == "test":
    import pytest
    sys.exit(pytest.main(["-q", "tests/test_thruster_nonintrusive.py"]))
from scripts.evaluate import main
main(sys.argv[2:])
PY
}
run_with_reference test
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for system in clean S0 S1
do
  run_with_reference --system "$system" --side test
done
s2=s2_tfgridnet_thruster
s3=s3_whisper_lora_thruster
python scripts/train.py --config "configs/$s2.yaml"
python scripts/train.py --config "configs/$s3.yaml"
run_with_reference --system S2 --side test --ckpt "runs/$s2/best.pt"
run_with_reference --system S3 --side test --ckpt "runs/$s3/best.pt"
CUDA_VISIBLE_DEVICES='' python scripts/make_results.py
```

Expect 28,539 and 104,014 training utterances respectively and 2,703 dev-clean files. Compare `runs/results/summary.md` with the tables here. To check a new run, project the same nine fields in header order into a separate copy of the CSV beside a copy of the verifier.

### Deviations and checks

- The study design describes RTX 6000 Ada hardware. Both fresh fits used one GeForce RTX 3090 sequentially. A first-step memory failure prompted expandable CUDA allocator segments. The example selects GPU 0. Device numbering is local.
- The supplied environment pairs PyTorch 2.14.1 with TorchAudio 2.11.0 and pins NumPy 1.26.4. The rerun matched both Torch packages at 2.11.0+cu126, used NumPy 2.2.6 for ESPnet 202511 and rebuilt PESQ. Identical numerical trajectories cannot be assumed.
- The Windows drive-path test expected a ValueError that Linux did not raise. It failed in the initial run and was deselected on rerun. The initial core run had 180 passes, four skips and 16 deselections alongside that failure. Three separate metric tests passed. The wrapper relocates the sorted dev-clean lookup for the same nonmatching SQUIM reference.

## Limits and next experiments

- **Temporal separation.** Preparation uses early gaps and pre-roll for noise and early indices for impulse responses. Whole-take drift and chirp refinement can still move early cuts. Source inspection found no direct use of held-out speech in training pairs. Mask later blocks and compare early synchronization, filters and selected checkpoints. Development shares the simulated acoustics. Document when mixture ranges were fixed given inspection of test SNR and filter fit.
- **Reference quality.** Evaluation fallback lag medians span the full index. Development selection filters to early rows and handles missing peak-to-sidelobe ratios differently. These evaluation lags affect intrusive scores without a direct route to WER. Count fallbacks by split and channel and test consistent rules. Separate off playback adds propagation and alignment differences. The preparation code evaluates an early filter on test data. Claims about a separately fitted test filter need provenance, and fit changes alone cannot establish movement.
- **Generalization.** Level varies with take, path and time. Sentence intervals condition on these recordings and weights. Check speaker and chapter reuse, omit blocks and run paired sentence swaps where exchangeability is plausible. Repeat training seeds and collect independent sessions across days, geometries, motion and live speakers.
- **Mechanisms.** Match training budgets and development WER criteria, then vary generic versus vehicle noise with fixed impulse responses. Prespecify repetition handling and track insertions. Test filtering and dry versus reverberant supervision with fresh decoding. Spectral summaries and quality predictors cannot establish audible benefit. Measure blinded listening, latency and energy before inferring operational utility.
