"""Real dev set: train-side L1/L2 cuts against the lag-shifted clean-take cut (Task 4.3)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from uwse.thruster.devset import load_dev_items, shift_reference

PREP = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "prepared")
HAVE = os.path.isfile(os.path.join(PREP, "cuts", "index.jsonl"))


def test_shift_reference():
    c = np.arange(10, dtype=float) + 1
    np.testing.assert_array_equal(shift_reference(c, 2, 10), [0, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    np.testing.assert_array_equal(shift_reference(c, -3, 8), [4, 5, 6, 7, 8, 9, 10, 0])
    assert shift_reference(c, 0, 12).size == 12


@pytest.mark.skipif(not HAVE, reason="needs data/prepared")
def test_dev_items_train_side_only():
    items = load_dev_items(PREP)
    assert len(items) == 35 * 2 * 4
    assert {it["idx"] for it in items} == set(range(35))
    assert {it["level"] for it in items} == {"L1", "L2"}
    for it in items[:20]:
        assert it["noisy"].shape == it["ref"].shape
        a, b = it["interval"]
        assert 0 < a < b <= it["noisy"].size
        assert it["text"]


@pytest.mark.skipif(not HAVE, reason="needs data/prepared")
def test_dev_rotate_subset_and_lag_fallback():
    items = load_dev_items(PREP, channels="rotate")
    assert len(items) == 70
    assert sorted({it["ch"] for it in items}) == [0, 1, 2, 3]
    rows = [json.loads(ln) for ln in open(os.path.join(PREP, "cuts", "index.jsonl"))]
    low = [r for r in rows if r["side"] == "train" and r["level"] in ("L1", "L2")
           and r["lag_psr_db"] is not None and r["lag_psr_db"] < 3]
    full = {(it["level"], it["ch"], it["idx"]): it for it in load_dev_items(PREP)}
    for r in low[:5]:
        it = full[(r["level"], r["ch"], r["idx"])]
        same = [q["lag_samples"] for q in rows if q["take"] == r["take"] and q["ch"] == r["ch"]
                and q["side"] == "train" and q["played"]
                and (q["lag_psr_db"] is None or q["lag_psr_db"] >= 3)]
        assert it["lag"] == int(round(np.median(same)))
