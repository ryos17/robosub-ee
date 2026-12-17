"""Fine-tuning entry point (speech enhancement and Whisper-LoRA).

Builds the adapter and the datasets named in a condition YAML (configs/*.yaml) and
runs `uwse.train.loop.train` (or `uwse.train.whisper_lora.train_whisper_lora` for
``task: whisper_lora``).

Usage (from the project root, research/uw_thruster_denoising)::

    python scripts/train.py --config configs/<cond>.yaml                 # first seed
    python scripts/train.py --config configs/<cond>.yaml --all-seeds     # seeds in sequence
    python scripts/train.py --config configs/<cond>.yaml --smoke         # throughput test
    python scripts/train.py --config configs/<cond>.yaml --set train.param_mode=lora \\
        --set run_name=<cond>_lora_r8
    python scripts/train.py --config configs/<cond>.yaml --dry-run       # build only

``--smoke`` trains ~20 steps on `SyntheticPairs` (no corpora needed) with the
config's real batching and writes the measured throughput (audio s per
device-compute s) to runs/<run_name>_smoke/summary.json.

Data kinds: ``synthetic``, ``replay`` (measured IRs + a noise bank) and ``thruster``
(`uwse.thruster.pairs.ThrusterPairs`: LibriSpeech from ``data.file_list`` convolved
with the pool IRs of ``data.prepared`` plus its train-side thruster noise). With
``thruster`` the checkpoint is selected on the real dev set (`uwse.thruster.devset`,
train-side L1/L2 cuts against the clean take; config section ``dev``): by dev SI-SDR
for SE runs and by greedy dev WER for ``task: whisper_lora``. ``--smoke`` then keeps
the real data and runs ~30 steps plus one dev evaluation on ``dev.smoke_items`` items.

Run directory: runs/<run_name>_s<seed>/, or runs/<run_name>/ with ``seed_suffix:
false``. It holds best.pt (selected checkpoint), last.pt + last_state.pt (resume),
train_log.jsonl, config.json and summary.json. Training jobs are long: run them in
tmux (e.g. ``1_uwthr_s2``); the run resumes from last.pt if relaunched with the same
command.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Any

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from uwse.train.datasets import (  # noqa: E402
    ReplayPairs,
    SyntheticPairs,
    build_val_set,
    list_audio_files,
)
from uwse.train.loop import TrainConfig, seed_everything, train  # noqa: E402


# ---------------------------------------------------------------------------
# config handling
# ---------------------------------------------------------------------------
def load_config(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def apply_overrides(cfg: dict[str, Any], sets: list[str]) -> dict[str, Any]:
    """``--set a.b.c=value`` (value parsed as YAML) into a nested dict copy."""
    cfg = copy.deepcopy(cfg)
    for s in sets:
        key, _, val = s.partition("=")
        if not _:
            raise ValueError(f"--set expects key=value, got {s!r}")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def _path(p: str | None) -> str | None:
    if p is None:
        return None
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def _check_not_datasets(path: str | None) -> None:
    # /datasets/ is read-only by user policy: never write frozen sets or runs there.
    # On Windows "/datasets" resolves to "<drive>:\datasets", so compare without the drive.
    if not path:
        return
    p = os.path.splitdrive(os.path.abspath(path))[1].replace("\\", "/")
    if p == "/datasets" or p.startswith("/datasets/"):
        raise ValueError(f"refusing to write under /datasets/: {path}")


def _load_fir(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    p = _path(path)
    if p.endswith(".npy"):
        return np.load(p)
    from uwse import audio
    x, _ = audio.load(p)
    return x


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------
def build_datasets(cfg: dict[str, Any], fs_model: int, seed: int, segment_s: float | None,
                   val_segment_s: float | None):
    """(train_ds, val_ds) for the data section of a condition config."""
    d = cfg["data"]
    kind = d["kind"]
    n_train = int(d.get("n_train_items", 1_000_000))
    n_val = int(d.get("n_val_items", 900))
    val_seed = int(d.get("val_seed", 20261027))
    params = dict(d.get("params") or {})

    if kind == "synthetic":
        dur = (segment_s or 4.0) + 1.0
        tr = SyntheticPairs(n_train, fs_model, dur, seed=seed)
        va = SyntheticPairs(n_val, fs_model, dur, seed=val_seed)
        return tr, va

    if kind == "thruster":
        from uwse.thruster.pairs import ThrusterPairs

        if fs_model != 16000:
            raise ValueError("data.kind thruster is 16 kHz only")
        rows = load_file_list(d["file_list"])
        tr = ThrusterPairs.from_prepared(
            _path(d.get("prepared", "data/prepared")), [r["path"] for r in rows],
            durations=[float(r["dur_s"]) for r in rows], n_items=n_train, seed=seed,
            segment_s=segment_s, snr_range=tuple(d.get("snr_range", (-15.0, 5.0))),
            level_dbfs_range=tuple(d.get("level_dbfs_range", (-35.0, -15.0))),
            ir_stretch=float(d.get("ir_stretch", 0.02)), max_s=d.get("max_utt_s"))
        print(f"[data] thruster: {len(tr.clean)} utterances, {len(tr.irs)} IRs, "
              f"{len(tr.noises)} noise files", flush=True)
        return tr, None  # validation: the real dev set (dev_items / val_fn)

    train_clean = list_audio_files(_path(d["train_clean"]))
    val_clean = list_audio_files(_path(d["val_clean"]))
    if not train_clean or not val_clean:
        raise FileNotFoundError(f"no clean speech under {d['train_clean']!r} / {d['val_clean']!r}")

    if kind == "replay":
        from uwse.uwsim.noise import NoiseBank

        fs_sim = int(d.get("fs_sim", fs_model))
        noise = NoiseBank(_path(d["noise_root"]), fs=fs_sim) if d.get("noise_root") else None
        common = dict(fs_sim=fs_sim, chain=_load_fir(d.get("chain_fir")), irs=_path(d["ir_dir"]), **params)
        tr = ReplayPairs(train_clean, noise, fs_model, n_items=n_train, seed=seed, segment_s=segment_s,
                         noise_split="train", **common)
        va = ReplayPairs(val_clean, noise, fs_model, n_items=n_val, seed=val_seed, segment_s=val_segment_s,
                         noise_split="train", **common)
    else:
        raise ValueError(f"unknown data.kind {kind!r}")

    val_dir = _path(d.get("val_dir"))
    if val_dir:
        _check_not_datasets(val_dir)
        va = build_val_set(va, n_val, out_dir=val_dir, fs=fs_model)
    return tr, va


def load_file_list(path: str) -> list[dict[str, Any]]:
    """Rows of data/librispeech_train.jsonl (scripts/librispeech_list.py)."""
    with open(_path(path), encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def dev_items(cfg: dict[str, Any], smoke: bool = False) -> list[dict[str, Any]]:
    """Real dev set (train side only) per the config's ``dev`` section."""
    from uwse.thruster.devset import load_dev_items

    dv = dict(cfg.get("dev") or {})
    max_items = dv.get("max_items")
    if smoke:
        max_items = int(dv.get("smoke_items", 16))
    items = load_dev_items(_path(cfg["data"].get("prepared", "data/prepared")),
                           levels=tuple(dv.get("levels", ("L1", "L2"))),
                           channels=dv.get("channels", "all"), max_items=max_items)
    if not items:
        raise RuntimeError("empty dev set")
    print(f"[dev] {len(items)} dev items (train side; {sorted({it['level'] for it in items})}, "
          f"channels {dv.get('channels', 'all')})", flush=True)
    return items


def _smoke_thruster(tcfg: TrainConfig, args: argparse.Namespace) -> None:
    tcfg.run_name += "_smoke"
    tcfg.max_steps = args.steps or 30
    tcfg.warmup_steps = min(tcfg.warmup_steps, 5)
    tcfg.eval_every = tcfg.max_steps
    tcfg.log_every = 5
    tcfg.resume = False
    tcfg.patience = 10**9


def _run_name(cfg: dict[str, Any], seed: int) -> str:
    base = cfg.get("run_name", "run")
    return f"{base}_s{seed}" if cfg.get("seed_suffix", True) else base


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
def run_se(cfg: dict[str, Any], seed: int, args: argparse.Namespace) -> dict[str, Any]:
    from uwse.adapters import build

    tcfg = TrainConfig.from_dict(cfg.get("train", {}))
    tcfg.seed = seed
    tcfg.run_name = _run_name(cfg, seed)
    tcfg.out_dir = _path(tcfg.out_dir)
    if args.device:
        tcfg.device = args.device
    if args.steps:
        tcfg.max_steps = args.steps
    thruster = cfg["data"]["kind"] == "thruster"
    if args.smoke and thruster:
        _smoke_thruster(tcfg, args)
    elif args.smoke:
        cfg = copy.deepcopy(cfg)
        cfg["data"] = {"kind": "synthetic", "n_train_items": 4096, "n_val_items": 8}
        tcfg.run_name += "_smoke"
        tcfg.max_steps = args.steps or 20
        tcfg.warmup_steps = min(tcfg.warmup_steps, 5)
        tcfg.eval_every = tcfg.max_steps
        tcfg.log_every = 5
        tcfg.resume = False
        tcfg.patience = 10**9
    _check_not_datasets(tcfg.out_dir)

    a = cfg["adapter"]
    # seed BEFORE the model exists: from-scratch init (C10) and LoRA init depend on it
    seed_everything(seed, tcfg.deterministic)
    adapter = build(a["name"], device=str(tcfg.resolved_device()), **(a.get("kwargs") or {}))
    adapter.load_pretrained()
    fs = int(adapter.sample_rate)
    train_ds, val_ds = build_datasets(cfg, fs, seed, tcfg.segment_s,
                                      tcfg.val_segment_s or tcfg.segment_s)
    val_fn = None
    if thruster:
        from uwse.thruster.validate import SEDevSISDR

        val_fn = SEDevSISDR(dev_items(cfg, smoke=args.smoke))
        print(f"[dev] input SI-SDR {np.mean(val_fn.input_sisdr):.2f} dB", flush=True)
    print(f"[train] {tcfg.run_name}: adapter={a['name']} fs={fs} data={cfg['data']['kind']} "
          f"accum={tcfg.resolved_accum()} device={tcfg.resolved_device()}", flush=True)
    if args.dry_run:
        item = train_ds[(0, 0)]
        print(f"[dry-run] first item: noisy {tuple(item[0].shape)} target {tuple(item[1].shape)} "
              f"meta {json.dumps({k: v for k, v in item[2].items() if k != 'path'}, default=str)}")
        return {"dry_run": True}
    res = train(adapter, train_ds, val_ds, tcfg, val_fn=val_fn)
    out = {"run_dir": res.run_dir, "step": res.step, "best_val": res.best_val,
           "best_step": res.best_step, "stopped_early": res.stopped_early,
           "throughput_audio_s_per_compute_s": res.throughput_compute,
           "throughput_audio_s_per_wall_s": res.throughput_wall}
    with open(os.path.join(res.run_dir, "condition.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


def run_whisper(cfg: dict[str, Any], seed: int, args: argparse.Namespace) -> dict[str, Any]:
    from uwse.train.whisper_lora import (LoRASpec, TranscribedAudio, load_librispeech_transcripts,
                                         train_whisper_lora)

    tcfg = TrainConfig.from_dict(cfg.get("train", {}))
    tcfg.seed = seed
    tcfg.run_name = _run_name(cfg, seed)
    tcfg.out_dir = _path(tcfg.out_dir)
    if args.device:
        tcfg.device = args.device
    if args.steps:
        tcfg.max_steps = args.steps
    thruster = cfg["data"]["kind"] == "thruster"
    if args.smoke and thruster:
        _smoke_thruster(tcfg, args)
    _check_not_datasets(tcfg.out_dir)
    w = cfg.get("whisper", {})
    lora = LoRASpec(**(w.get("lora") or {}))
    if "target_modules" in (w.get("lora") or {}):
        lora.target_modules = tuple(lora.target_modules)
    if args.smoke and not thruster:
        raise SystemExit("--smoke is not defined for C8 (needs transcripts); use --steps 20")
    seed_everything(seed, tcfg.deterministic)
    train_ds, val_ds = build_datasets(cfg, 16000, seed, None, None)
    val_fn = None
    if thruster:
        from uwse.thruster.validate import WhisperDevWER

        transcripts = {r["utt_id"]: r["text"] for r in load_file_list(cfg["data"]["file_list"])}
        val_fn = WhisperDevWER(dev_items(cfg, smoke=args.smoke),
                               batch_size=int((cfg.get("dev") or {}).get("batch_size", 8)))
    else:
        transcripts = load_librispeech_transcripts(_path(cfg["data"]["transcripts_root"]))
    train_ds = TranscribedAudio(train_ds, transcripts)
    val_ds = TranscribedAudio(val_ds, transcripts) if val_ds is not None else None
    print(f"[train] {tcfg.run_name}: whisper_lora data={cfg['data']['kind']} "
          f"batch={tcfg.batch_size} accum={tcfg.resolved_accum()} device={tcfg.resolved_device()}",
          flush=True)
    if args.dry_run:
        wav, text = train_ds[(0, 0)]
        print(f"[dry-run] first item: audio {tuple(wav.shape)} text {text[:60]!r}")
        return {"dry_run": True}
    res = train_whisper_lora(train_ds, val_ds, tcfg, model_name=w.get("model", "openai/whisper-large-v3"),
                             lora=lora, gradient_checkpointing=bool(w.get("gradient_checkpointing", True)),
                             val_fn=val_fn)
    out = {"run_dir": res.run_dir, "step": res.step, "best_val": res.best_val,
           "best_step": res.best_step, "stopped_early": res.stopped_early,
           "throughput_audio_s_per_compute_s": res.throughput_compute,
           "throughput_audio_s_per_wall_s": res.throughput_wall}
    with open(os.path.join(res.run_dir, "condition.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override train.max_steps")
    ap.add_argument("--smoke", action="store_true", help="~20 steps on synthetic data; throughput")
    ap.add_argument("--seed", type=int, default=None, help="one seed (default: first of seeds)")
    ap.add_argument("--all-seeds", action="store_true", help="run every seed in sequence")
    ap.add_argument("--device", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true", help="build adapter + data, then exit")
    args = ap.parse_args(argv)

    cfg = apply_overrides(load_config(_path(args.config)), args.set)
    seeds = list(cfg.get("seeds") or [0])
    if args.seed is not None:
        seeds = [args.seed]
    elif not args.all_seeds:
        seeds = seeds[:1]
    task = cfg.get("task", "se")
    results = []
    for seed in seeds:
        fn = run_whisper if task == "whisper_lora" else run_se
        r = fn(cfg, int(seed), args)
        print("[train] result " + json.dumps(r), flush=True)
        results.append(r)
    return results


if __name__ == "__main__":
    main()
