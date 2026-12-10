"""Statistics, LaTeX macros, summary tables and the results figure (plan Task 5.2).

    python scripts/make_results.py [--root .] [--n-boot 10000] [--seed 0] [--no-figure]

Reads every ``runs/eval/<system>/test/metrics.jsonl`` that exists (clean, S0,
S1, S2, S3) and computes, per system x level (L1, L2, All = L1+L2 pooled) and
per channel:

- corpus WER (summed errors / summed reference words) with a 95 % cluster
  bootstrap CI (:func:`uwse.evaluation.stats.cluster_bootstrap_wer`);
  clusters are sentences (``idx``), so the four hydrophones of a sentence, and
  in the pooled level both takes of it, resample together;
- the paired WER difference vs S0 on the same items
  (:func:`~uwse.evaluation.stats.paired_bootstrap_wer`), in percentage points;
- the mean and CI of every audio metric (``cluster_bootstrap_mean``) and its
  paired difference vs the S0 input (``paired_bootstrap_mean``);
- a two-sided bootstrap p-value per paired difference, Holm-corrected within
  each metric over the system x level comparisons
  (:func:`~uwse.evaluation.stats.holm`).

Outputs:

- ``paper/results.tex``: one macro per number, ``\\<Metric><System><Level>``
  (+ ``Lo``/``Hi``), ``\\D...`` paired differences (+ ``Lo``/``Hi``),
  ``\\P...`` Holm-adjusted p-values, ``\\C<Metric><System><Base><Level>`` / ``\\Q...``
  head-to-head contrasts (S2-S1, S3-S2, S3-S1; own Holm family), ``\\Wer<System><Level>Ch<N>`` per channel,
  counts and training facts. Every macro of the full grid is defined; a system
  without metrics yet expands to ``--``. Each line is
  ``\\providecommand{\\X}{}\\renewcommand{\\X}{...}``, so the file can be input
  more than once.
- ``runs/results/summary.md`` (readable tables) and ``runs/results/summary.json``.
- ``paper/fig_results.pdf``: WER and DNSMOS OVRL by system and level, 95 % CIs.

Torch-free; needs numpy, scipy and (for the figure) matplotlib.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uwse.evaluation import stats  # noqa: E402

# (macro name, metrics.jsonl key, decimals); WER is handled as a ratio, in %
METRICS = (
    ("Wer", None, 1),
    ("Pesq", "pesq_wb", 2),
    ("Estoi", "estoi", 2),
    ("Sisdr", "si_sdr", 1),
    ("Sig", "dnsmos_sig", 2),
    ("Bak", "dnsmos_bak", 2),
    ("Ovrl", "dnsmos_ovrl", 2),
    ("Pdeight", "dnsmos_p808", 2),
    ("Sqstoi", "squim_stoi", 2),
    ("Sqpesq", "squim_pesq", 2),
    ("Sqsisdr", "squim_sisdr", 1),
    ("Sqmos", "squim_mos", 2),
)
METRIC_NAMES = tuple(m[0] for m in METRICS)
DECIMALS = {m[0]: m[2] for m in METRICS}
LABELS = {"Wer": "WER %", "Pesq": "PESQ", "Estoi": "ESTOI", "Sisdr": "SI-SDR dB", "Sig": "SIG", "Bak": "BAK",
          "Ovrl": "OVRL", "Pdeight": "P.808", "Sqstoi": "SQ-STOI", "Sqpesq": "SQ-PESQ", "Sqsisdr": "SQ-SI-SDR",
          "Sqmos": "SQ-MOS"}

SYSTEMS = (("clean", "Clean"), ("S0", "Szero"), ("S1", "Sone"), ("S2", "Stwo"), ("S3", "Sthree"))
SYS_MACRO = dict(SYSTEMS)
NOISY_LEVELS = (("Lone", ("L1",)), ("Ltwo", ("L2",)), ("All", ("L1", "L2")))
CLEAN_LEVELS = (("Clean", ("clean",)),)
CH_NAMES = ("Zero", "One", "Two", "Three")
COMPARED = ("S1", "S2", "S3")  # paired vs S0
# secondary head-to-head contrasts (system, base); own Holm family per metric
CONTRASTS = (("S2", "S1"), ("S3", "S2"), ("S3", "S1"))
TRAIN_RUNS = (("Stwo", "s2_tfgridnet_thruster"), ("Sthree", "s3_whisper_lora_thruster"))
MISSING = "--"


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------
def fmt(v, dec: int) -> str:
    """Fixed decimals, ``--`` for missing, typeset minus, no ``-0.0``."""
    if v is None or not math.isfinite(v):
        return MISSING
    s = f"{v:.{dec}f}"
    if s.startswith("-"):
        return s[1:] if float(s) == 0 else r"\ensuremath{-}" + s[1:]
    return s


def fmt_p(p) -> str:
    if p is None or not math.isfinite(p):
        return MISSING
    return r"\ensuremath{<}0.001" if p < 0.001 else f"{p:.3f}"


def two_sided_p(reps: np.ndarray) -> float:
    """Bootstrap two-sided p-value of H0: difference = 0."""
    r = np.asarray(reps, np.float64)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan")
    return float(min(1.0, 2.0 * min(np.mean(r <= 0), np.mean(r >= 0))))


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_eval(eval_dir: str, side: str = "test") -> dict[str, list[dict]]:
    out = {}
    for sysname, _ in SYSTEMS:
        p = os.path.join(eval_dir, sysname, side, "metrics.jsonl")
        if os.path.exists(p):
            rows = load_rows(p)
            if rows:
                out[sysname] = rows
    return out


def _vals(rows, key) -> np.ndarray:
    return np.array([np.nan if r.get(key) is None else float(r[key]) for r in rows], np.float64)


def _key(r) -> tuple:
    return (r["level"], int(r["ch"]), int(r["idx"]))


def _levels(sysname):
    return CLEAN_LEVELS if sysname == "clean" else NOISY_LEVELS


def _res(b: stats.BootstrapResult, scale: float = 1.0, n: int | None = None) -> dict:
    d = {"estimate": scale * b.estimate, "ci_low": scale * b.ci_low, "ci_high": scale * b.ci_high,
         "se": scale * b.se}
    if n is not None:
        d["n"] = n
    return d


def _nan_res(n=0) -> dict:
    return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"), "n": n}


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def _point(rows, metric, key, n_boot, seed) -> dict:
    cl = [int(r["idx"]) for r in rows]
    if metric == "Wer":
        b = stats.cluster_bootstrap_wer(_vals(rows, "errors"), _vals(rows, "n_ref"), cl, n_boot=n_boot, seed=seed)
        return _res(b, 100.0, len(rows))
    v = _vals(rows, key)
    if not np.isfinite(v).any():
        return _nan_res(len(rows))
    b = stats.cluster_bootstrap_mean(v, cl, n_boot=n_boot, seed=seed)
    return _res(b, 1.0, int(np.isfinite(v).sum()))


def _paired(rows, base, metric, key, n_boot, seed) -> dict:
    """``rows`` minus ``base`` on the items present in both (matched by level, ch, idx)."""
    bmap = {_key(r): r for r in base}
    a = [r for r in rows if _key(r) in bmap]
    b = [bmap[_key(r)] for r in a]
    if not a:
        return {**_nan_res(), "p_raw": float("nan")}
    cl = [int(r["idx"]) for r in a]
    if metric == "Wer":
        if [r["n_ref"] for r in a] != [r["n_ref"] for r in b]:
            raise ValueError("paired WER: reference word counts differ between systems")
        res = stats.paired_bootstrap_wer(_vals(a, "errors"), _vals(b, "errors"), _vals(a, "n_ref"), cl,
                                         n_boot=n_boot, seed=seed)
        scale = 100.0
    else:
        va, vb = _vals(a, key), _vals(b, key)
        if not (np.isfinite(va) & np.isfinite(vb)).any():
            return {**_nan_res(), "p_raw": float("nan")}
        res = stats.paired_bootstrap_mean(va, vb, cl, n_boot=n_boot, seed=seed)
        scale = 1.0
    out = _res(res, scale, len(a))
    out["p_raw"] = two_sided_p(res.replicates)
    return out


def compute(by_sys: dict[str, list[dict]], n_boot: int = stats.DEFAULT_N_BOOT, seed: int = 0) -> dict:
    results, per_channel, paired = {}, {}, {}
    for sysname, rows in by_sys.items():
        results[sysname], per_channel[sysname] = {}, {}
        for lev, raw_levels in _levels(sysname):
            sub = [r for r in rows if r["level"] in raw_levels]
            if not sub:
                continue
            results[sysname][lev] = {m: _point(sub, m, k, n_boot, seed) for m, k, _ in METRICS}
            per_channel[sysname][lev] = {}
            for ch in sorted({int(r["ch"]) for r in sub}):
                cs = [r for r in sub if int(r["ch"]) == ch]
                per_channel[sysname][lev][ch] = _point(cs, "Wer", None, n_boot, seed)
    base = by_sys.get("S0")
    if base is not None:
        for sysname in COMPARED:
            if sysname not in by_sys:
                continue
            paired[sysname] = {}
            for lev, raw_levels in NOISY_LEVELS:
                sub = [r for r in by_sys[sysname] if r["level"] in raw_levels]
                bsub = [r for r in base if r["level"] in raw_levels]
                if sub and bsub:
                    paired[sysname][lev] = {m: _paired(sub, bsub, m, k, n_boot, seed) for m, k, _ in METRICS}
        # Holm within each metric family over the system x level comparisons
        for m in METRIC_NAMES:
            cells = [paired[s][lev][m] for s in paired for lev in paired[s]]
            ok = [c for c in cells if math.isfinite(c["p_raw"])]
            for c in cells:
                c["p_holm"] = float("nan")
            if ok:
                _, adj = stats.holm([c["p_raw"] for c in ok])
                for c, p in zip(ok, adj):
                    c["p_holm"] = float(p)
    contrasts = {}
    for sysname, basename in CONTRASTS:
        if sysname not in by_sys or basename not in by_sys:
            continue
        key = f"{sysname}-{basename}"
        contrasts[key] = {}
        for lev, raw_levels in NOISY_LEVELS:
            sub = [r for r in by_sys[sysname] if r["level"] in raw_levels]
            bsub = [r for r in by_sys[basename] if r["level"] in raw_levels]
            if sub and bsub:
                contrasts[key][lev] = {m: _paired(sub, bsub, m, k, n_boot, seed) for m, k, _ in METRICS}
    _holm_family(contrasts)
    return {"results": results, "per_channel": per_channel, "paired": paired, "contrasts": contrasts}


def _holm_family(fam: dict) -> None:
    """Holm-correct ``p_raw`` within each metric over all comparison x level cells of ``fam``."""
    for m in METRIC_NAMES:
        cells = [fam[s][lev][m] for s in fam for lev in fam[s]]
        ok = [c for c in cells if math.isfinite(c["p_raw"])]
        for c in cells:
            c["p_holm"] = float("nan")
        if ok:
            _, adj = stats.holm([c["p_raw"] for c in ok])
            for c, p in zip(ok, adj):
                c["p_holm"] = float(p)


def counts(by_sys: dict[str, list[dict]], dev: dict[str, list[dict]]) -> dict:
    ref = by_sys.get("S0") or next(iter(by_sys.values()), [])
    first_level = sorted({r["level"] for r in ref})[:1]
    lvl_rows = [r for r in ref if r["level"] in first_level]
    dev_rows = dev.get("S0") or next(iter(dev.values()), [])
    return {
        "NTestSentences": len({int(r["idx"]) for r in ref}) or None,
        "NHydrophones": len({int(r["ch"]) for r in ref}) or None,
        "NTestItems": len(lvl_rows) or None,
        "NTrainSentences": len({int(r["idx"]) for r in dev_rows}) or None,
    }


def training_facts(runs_dir: str) -> dict:
    """Total and best step of each training run, from its train_log.jsonl (+ summary.json)."""
    out = {}
    for macro, name in TRAIN_RUNS:
        steps = best = None
        log = os.path.join(runs_dir, name, "train_log.jsonl")
        if os.path.exists(log):
            rows = load_rows(log)
            st = [int(r["step"]) for r in rows if "step" in r]
            steps = max(st) if st else None
            val = [r for r in rows if r.get("val_loss") is not None]
            if val:
                last = val[-1]
                if last.get("best_step") is not None:
                    best = int(last["best_step"])
                else:
                    best = int(min(val, key=lambda r: r["val_loss"])["step"])
        summ = os.path.join(runs_dir, name, "summary.json")
        if os.path.exists(summ):
            with open(summ) as f:
                s = json.load(f)
            if s.get("step") is not None:
                steps = int(s["step"])
        out[f"{macro}Steps"] = steps
        out[f"{macro}BestStep"] = best
    return out


# ---------------------------------------------------------------------------
# macros
# ---------------------------------------------------------------------------
def build_macros(res: dict, cnt: dict, train: dict) -> dict[str, str]:
    m: dict[str, str] = {}
    results, per_channel, paired = res["results"], res["per_channel"], res["paired"]
    for metric in METRIC_NAMES:
        dec = DECIMALS[metric]
        for sysname, sm in SYSTEMS:
            for lev, _ in _levels(sysname):
                r = results.get(sysname, {}).get(lev, {}).get(metric) or _nan_res()
                m[f"{metric}{sm}{lev}"] = fmt(r["estimate"], dec)
                m[f"{metric}{sm}{lev}Lo"] = fmt(r["ci_low"], dec)
                m[f"{metric}{sm}{lev}Hi"] = fmt(r["ci_high"], dec)
        for sysname in COMPARED:
            sm = SYS_MACRO[sysname]
            for lev, _ in NOISY_LEVELS:
                d = paired.get(sysname, {}).get(lev, {}).get(metric) or {**_nan_res(), "p_holm": float("nan")}
                m[f"D{metric}{sm}{lev}"] = fmt(d["estimate"], dec)
                m[f"D{metric}{sm}{lev}Lo"] = fmt(d["ci_low"], dec)
                m[f"D{metric}{sm}{lev}Hi"] = fmt(d["ci_high"], dec)
                m[f"P{metric}{sm}{lev}"] = fmt_p(d.get("p_holm", float("nan")))
        for sysname, basename in CONTRASTS:
            cm = SYS_MACRO[sysname] + SYS_MACRO[basename]
            for lev, _ in NOISY_LEVELS:
                d = (res.get("contrasts", {}).get(f"{sysname}-{basename}", {}).get(lev, {}).get(metric)
                     or {**_nan_res(), "p_holm": float("nan")})
                m[f"C{metric}{cm}{lev}"] = fmt(d["estimate"], dec)
                m[f"C{metric}{cm}{lev}Lo"] = fmt(d["ci_low"], dec)
                m[f"C{metric}{cm}{lev}Hi"] = fmt(d["ci_high"], dec)
                m[f"Q{metric}{cm}{lev}"] = fmt_p(d.get("p_holm", float("nan")))
    for sysname, sm in SYSTEMS:
        for lev, _ in _levels(sysname):
            for ch, chn in enumerate(CH_NAMES):
                r = per_channel.get(sysname, {}).get(lev, {}).get(ch) or _nan_res()
                m[f"Wer{sm}{lev}Ch{chn}"] = fmt(r["estimate"], 1)
                m[f"Wer{sm}{lev}Ch{chn}Lo"] = fmt(r["ci_low"], 1)
                m[f"Wer{sm}{lev}Ch{chn}Hi"] = fmt(r["ci_high"], 1)
    for k, v in {**cnt, **train}.items():
        m[k] = MISSING if v is None else str(v)
    return m


def write_tex(macros: dict[str, str], path: str, header: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = [f"% {ln}" if ln else "%" for ln in header.splitlines()]
    for k, v in macros.items():
        lines.append(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_macros(tex: str) -> dict[str, str]:
    out = {}
    for ln in tex.splitlines():
        if ln.startswith("\\providecommand{\\"):
            name = ln[len("\\providecommand{\\"):ln.index("}")]
            tail = ln.split(f"\\renewcommand{{\\{name}}}{{", 1)[1]
            out[name] = tail[:-1]
    return out


# ---------------------------------------------------------------------------
# summary tables
# ---------------------------------------------------------------------------
def _plain(v, dec) -> str:
    return "-" if v is None or not math.isfinite(v) else f"{v:.{dec}f}"


def _p_md(p) -> str:
    if p is None or not math.isfinite(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _ci(r, dec) -> str:
    if not math.isfinite(r["estimate"]):
        return "-"
    return f"{_plain(r['estimate'], dec)} [{_plain(r['ci_low'], dec)}, {_plain(r['ci_high'], dec)}]"


def summary_md(res: dict, cnt: dict, train: dict, n_boot: int, seed: int) -> str:
    results, per_channel, paired = res["results"], res["per_channel"], res["paired"]
    out = ["# Results (test side)", "",
           f"Cluster bootstrap over sentences, {n_boot} resamples, seed {seed}, 95 % percentile CIs. "
           "WER in %, deltas vs S0 in percentage points / metric units; p = two-sided bootstrap, "
           "Holm-corrected per metric over system x level.", "",
           "Counts: " + ", ".join(f"{k} = {v}" for k, v in cnt.items()),
           "Training: " + ", ".join(f"{k} = {v}" for k, v in train.items()), ""]
    order = [(s, lev) for s, _ in SYSTEMS for lev, _ in _levels(s) if lev in results.get(s, {})]
    for title, metrics in (("Point estimates [95 % CI]", METRIC_NAMES),):
        out += [f"## {title}", ""]
        head = ["system", "level", "n"] + [LABELS[m] for m in metrics]
        out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for s, lev in order:
            r = results[s][lev]
            out.append("| " + " | ".join([s, lev, str(r["Wer"]["n"])] +
                                         [_ci(r[m], DECIMALS[m]) for m in metrics]) + " |")
        out.append("")
    if paired:
        out += ["## Paired difference vs S0 [95 % CI] (Holm p)", ""]
        head = ["system", "level", "n"] + [LABELS[m] for m in METRIC_NAMES]
        out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for s in paired:
            for lev, d in paired[s].items():
                cells = [f"{_ci(d[m], DECIMALS[m])} (p={_p_md(d[m]['p_holm'])})" for m in METRIC_NAMES]
                out.append("| " + " | ".join([s, lev, str(d["Wer"]["n"])] + cells) + " |")
        out.append("")
    if res.get("contrasts"):
        out += ["## Head-to-head contrasts [95 % CI] (Holm p within this family)", ""]
        head = ["contrast", "level", "n"] + [LABELS[m] for m in METRIC_NAMES]
        out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for s, levs in res["contrasts"].items():
            for lev, d in levs.items():
                cells = [f"{_ci(d[m], DECIMALS[m])} (p={_p_md(d[m]['p_holm'])})" for m in METRIC_NAMES]
                out.append("| " + " | ".join([s, lev, str(d["Wer"]["n"])] + cells) + " |")
        out.append("")
    out += ["## WER % per hydrophone [95 % CI]", ""]
    head = ["system", "level"] + [f"ch{c}" for c in range(len(CH_NAMES))]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s, lev in order:
        pc = per_channel[s][lev]
        out.append("| " + " | ".join([s, lev] + [_ci(pc[c], 1) if c in pc else "-"
                                                  for c in range(len(CH_NAMES))]) + " |")
    return "\n".join(out) + "\n"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def make_figure(res: dict, path: str) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("matplotlib missing: figure not written")
        return False
    results = res["results"]
    systems = [s for s, _ in SYSTEMS if s != "clean" and s in results]
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 6, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    # Okabe-Ito: blue / vermillion, plus marker shape so the levels survive greyscale
    style = {"L1": ("#0072B2", "o", -0.12, "Lone"), "L2": ("#D55E00", "s", 0.12, "Ltwo")}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.65), constrained_layout=True)
    for ax, metric, ylabel in ((axes[0], "Wer", "WER (%)"), (axes[1], "Ovrl", "DNSMOS OVRL")):
        cl = results.get("clean", {}).get("Clean", {}).get(metric)
        if cl and math.isfinite(cl["estimate"]):
            ax.axhspan(cl["ci_low"], cl["ci_high"], color="0.85", lw=0, zorder=0)
            ax.axhline(cl["estimate"], color="0.35", ls="--", lw=0.8, zorder=1, label="clean take")
        for lev, (color, marker, dx, lm) in style.items():
            xs, ys, lo, hi = [], [], [], []
            for i, s in enumerate(systems):
                r = results[s].get(lm, {}).get(metric)
                if r and math.isfinite(r["estimate"]):
                    xs.append(i + dx)
                    ys.append(r["estimate"])
                    lo.append(r["estimate"] - r["ci_low"])
                    hi.append(r["ci_high"] - r["estimate"])
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt=marker, color=color, ms=3.5, lw=0.9, capsize=1.8,
                            label=lev, zorder=3)
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels(systems)
        ax.set_xlim(-0.5, len(systems) - 0.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="0.9", lw=0.5, zorder=0)
        ax.set_ylim(bottom=0 if metric == "Wer" else 1.0)  # DNSMOS scale starts at 1
    axes[0].legend(loc="upper right", frameon=False, handlelength=1.2)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="project root (holds runs/ and paper/)")
    ap.add_argument("--side", default="test", choices=("test", "dev"))
    ap.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args(argv)
    runs = os.path.join(a.root, "runs")
    by_sys = load_eval(os.path.join(runs, "eval"), a.side)
    if not by_sys:
        raise SystemExit(f"no metrics under {runs}/eval/*/{a.side}/")
    dev = load_eval(os.path.join(runs, "eval"), "dev")
    res = compute(by_sys, a.n_boot, a.seed)
    cnt = counts(by_sys, dev)
    train = training_facts(runs)
    macros = build_macros(res, cnt, train)
    header = (f"Generated by scripts/make_results.py from runs/eval/*/{a.side}/metrics.jsonl -- do not edit.\n"
              f"Systems: {', '.join(by_sys)}; cluster bootstrap over sentences, {a.n_boot} resamples, seed {a.seed}.\n"
              "\\<Metric><System><Level>[Lo|Hi]; \\D...: paired difference vs S0 (WER in points);\n"
              "\\P...: two-sided bootstrap p, Holm-corrected per metric; '--' = not available yet.\n"
              "\\C<Metric><System><Base><Level>[Lo|Hi], \\Q...: head-to-head contrasts S2-S1, S3-S2, S3-S1\n"
              "(system minus base), Holm-corrected per metric within that family.")
    write_tex(macros, os.path.join(a.root, "paper", "results.tex"), header)
    rdir = os.path.join(runs, "results")
    os.makedirs(rdir, exist_ok=True)
    md = summary_md(res, cnt, train, a.n_boot, a.seed)
    with open(os.path.join(rdir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(rdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable({"side": a.side, "systems": list(by_sys), "n_boot": a.n_boot, "seed": a.seed,
                             **res, "counts": cnt, "training": train}), f, indent=1)
    if not a.no_figure:
        make_figure(res, os.path.join(a.root, "paper", "fig_results.pdf"))
    print(md)
    return macros


if __name__ == "__main__":
    main()
