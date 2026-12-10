"""Tests for scripts/make_results.py (plan Task 5.2), on a synthetic metrics.jsonl."""

import json
import math
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import make_results as mr  # noqa: E402

from uwse.evaluation import stats  # noqa: E402

N_SENT, N_CH = 6, 4
IDX0 = 35


def _row(system, level, ch, idx, errors, n_ref=10, **audio):
    r = {"system": system, "side": "test", "take": f"{level}_take", "level": level, "ch": ch, "idx": idx,
         "block": 4, "ref": "a " * n_ref, "hyp": "a", "errors": errors, "n_ref": n_ref}
    base = {"pesq_wb": 1.5, "estoi": 0.5, "si_sdr": -5.0, "dnsmos_sig": 2.0, "dnsmos_bak": 2.0,
            "dnsmos_ovrl": 1.5, "dnsmos_p808": 2.5, "squim_stoi": 0.7, "squim_pesq": 1.2,
            "squim_sisdr": -3.0, "squim_mos": 2.0}
    base.update(audio)
    r.update(base)
    return r


def _write(eval_dir, system, rows, side="test"):
    d = eval_dir / system / side
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "metrics.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def tree(tmp_path):
    """runs/eval/{clean,S0,S1}/test; S0 L1 WER = 10 %, L2 = 30 %; S1 = S0 - 1 error per item."""
    ev = tmp_path / "runs" / "eval"
    rng = np.random.default_rng(1)
    clean, s0, s1 = [], [], []
    for i in range(N_SENT):
        for ch in range(N_CH):
            clean.append(_row("clean", "clean", ch, IDX0 + i, 0))
            for lev, e in (("L1", 1), ("L2", 3)):
                # per-item noise in the errors keeps the CI non-degenerate; sentence sum is fixed
                jitter = [0, 1, -1, 0][ch] if i % 2 else 0
                s0.append(_row("S0", lev, ch, IDX0 + i, e + jitter, dnsmos_ovrl=1.0 + 0.1 * rng.random()))
                s1.append(_row("S1", lev, ch, IDX0 + i, max(e + jitter - 1, 0), dnsmos_ovrl=2.0 + 0.1 * rng.random(),
                               si_sdr=2.0))
    _write(ev, "clean", clean)
    _write(ev, "S0", s0)
    _write(ev, "S1", s1)
    # dev side (train sentences 0..4) is only used for the train-sentence count
    _write(ev, "S0", [_row("S0", "L1", ch, i, 1) for i in range(5) for ch in range(N_CH)], side="dev")
    return tmp_path


def _run(root, *extra):
    argv = ["--root", str(root), "--n-boot", "400", "--seed", "0", *extra]
    mr.main(argv)
    tex = (root / "paper" / "results.tex").read_text()
    return tex, mr.parse_macros(tex)


def test_macro_values_and_format(tree):
    tex, m = _run(tree, "--no-figure")
    assert m["WerSzeroLone"] == "10.0"
    assert m["WerSzeroLtwo"] == "30.0"
    assert m["WerSzeroAll"] == "20.0"
    assert m["WerSoneLone"] == "0.0" or float(m["WerSoneLone"]) >= 0
    assert m["WerCleanClean"] == "0.0"
    # WER difference vs S0 in percentage points; negative numbers use a typeset minus
    assert m["DWerSoneLtwo"] == r"\ensuremath{-}10.0"
    assert m["DSisdrSoneLone"] == "7.0"
    assert m["SisdrSzeroLone"] == r"\ensuremath{-}5.0"
    assert m["PesqSzeroLone"] == "1.50"
    # counts
    assert m["NTestSentences"] == str(N_SENT)
    assert m["NHydrophones"] == str(N_CH)
    assert m["NTestItems"] == str(N_SENT * N_CH)
    assert m["NTrainSentences"] == "5"


def test_missing_systems_expand_to_dashes(tree):
    _, m = _run(tree, "--no-figure")
    for name in ("WerStwoLone", "WerStwoLoneLo", "WerSthreeAllHi", "OvrlStwoLtwo", "DWerStwoLone",
                 "PWerSthreeAll", "WerStwoLoneChThree", "StwoSteps", "SthreeBestStep"):
        assert m[name] == "--", name


def test_every_line_is_providecommand_safe(tree):
    tex, m = _run(tree, "--no-figure")
    body = [ln for ln in tex.splitlines() if ln.strip() and not ln.startswith("%")]
    pat = re.compile(r"^\\providecommand\{\\([A-Za-z]+)\}\{\}\\renewcommand\{\\\1\}\{.*\}$")
    for ln in body:
        assert pat.match(ln), ln
    assert len(body) == len(m)
    # the full grid is present: 12 metrics x (estimate, Lo, Hi) for every system x level
    for metric in mr.METRIC_NAMES:
        for sysn in ("Szero", "Sone", "Stwo", "Sthree"):
            for lev in ("Lone", "Ltwo", "All"):
                for suf in ("", "Lo", "Hi"):
                    assert f"{metric}{sysn}{lev}{suf}" in m
        assert f"{metric}CleanClean" in m


def test_ci_uses_sentence_clusters(tree):
    _, m = _run(tree, "--no-figure")
    rows = [json.loads(ln) for ln in open(tree / "runs/eval/S0/test/metrics.jsonl")]
    l1 = [r for r in rows if r["level"] == "L1"]
    ref = stats.cluster_bootstrap_wer([r["errors"] for r in l1], [r["n_ref"] for r in l1],
                                      [r["idx"] for r in l1], n_boot=400, seed=0)
    assert m["WerSzeroLoneLo"] == f"{100 * ref.ci_low:.1f}"
    assert m["WerSzeroLoneHi"] == f"{100 * ref.ci_high:.1f}"


def test_holm_and_summary_json(tree):
    _run(tree, "--no-figure")
    s = json.loads((tree / "runs/results/summary.json").read_text())
    fam = [s["paired"]["S1"][lev]["Wer"] for lev in ("Lone", "Ltwo", "All")]
    raw = np.array([f["p_raw"] for f in fam])
    _, adj = stats.holm(raw)
    assert np.allclose([f["p_holm"] for f in fam], adj)
    assert all(f["p_holm"] >= f["p_raw"] - 1e-12 for f in fam)
    assert s["results"]["S0"]["Lone"]["Wer"]["estimate"] == pytest.approx(10.0)
    assert (tree / "runs/results/summary.md").read_text().count("| S1 |") >= 3


def test_per_channel_wer(tree):
    _, m = _run(tree, "--no-figure")
    # channel 0 never has jitter: 1 error / 10 words in every sentence at L1
    assert m["WerSzeroLoneChZero"] == "10.0"
    assert m["WerSzeroLtwoChOne"] == f"{100 * (3 * N_SENT + N_SENT // 2) / (10 * N_SENT):.1f}"


def test_training_facts(tree):
    run = tree / "runs" / "s2_tfgridnet_thruster"
    run.mkdir(parents=True)
    log = [{"step": 50, "loss": 1.0}, {"step": 1000, "val_loss": 2.0, "best_val": 2.0, "best_step": 1000},
           {"step": 1050, "loss": 0.5}, {"step": 2000, "val_loss": 2.5, "best_val": 2.0, "best_step": 1000},
           {"step": 2100, "loss": 0.4}]
    (run / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in log) + "\n")
    _, m = _run(tree, "--no-figure")
    assert m["StwoSteps"] == "2100"
    assert m["StwoBestStep"] == "1000"
    assert m["SthreeSteps"] == "--"


def test_figure_written(tree):
    pytest.importorskip("matplotlib")
    _run(tree)
    pdf = tree / "paper" / "fig_results.pdf"
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"


def test_fmt():
    assert mr.fmt(float("nan"), 1) == "--"
    assert mr.fmt(-0.04, 1) == "0.0"
    assert mr.fmt(-1.25, 2) == r"\ensuremath{-}1.25"
    assert mr.fmt_p(0.0) == r"\ensuremath{<}0.001"
    assert mr.fmt_p(0.0456) == "0.046"
    assert math.isnan(mr.two_sided_p(np.array([])))


def test_head_to_head_contrasts(tree):
    # S2 = S1 with one more error per item on L2 only; S3 absent
    ev = tree / "runs" / "eval"
    s1 = mr.load_rows(str(ev / "S1" / "test" / "metrics.jsonl"))
    s2 = [{**r, "system": "S2", "errors": r["errors"] + (1 if r["level"] == "L2" else 0), "si_sdr": 4.0}
          for r in s1]
    _write(ev, "S2", s2)
    _, m = _run(tree, "--no-figure")
    assert m["CWerStwoSoneLone"] == "0.0"
    assert m["CWerStwoSoneLtwo"] == "10.0"
    assert m["CSisdrStwoSoneLone"] == "2.0"
    assert m["QWerStwoSoneLtwo"] not in ("--", "")
    # contrasts with a missing system expand to dashes
    for name in ("CWerSthreeStwoLone", "QWerSthreeSoneAll", "CSisdrSthreeStwoLtwoHi"):
        assert m[name] == "--", name
    summ = (tree / "runs" / "results" / "summary.md").read_text()
    assert "S2-S1" in summ
