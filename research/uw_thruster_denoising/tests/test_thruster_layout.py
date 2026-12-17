"""Tests for uwse.thruster.layout (plan Task 2.1)."""

from __future__ import annotations

import os

import pytest

from uwse.thruster.layout import TEST_BLOCKS, TRAIN_BLOCKS, load_layout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "uw_thruster", "source", "speech_10min.json")
needs_data = pytest.mark.skipif(not os.path.exists(SRC), reason="data/uw_thruster absent")


def test_block_constants():
    assert TRAIN_BLOCKS == (0, 1, 2, 3) and TEST_BLOCKS == (4, 5, 6, 7)


@needs_data
def test_layout_counts_and_split():
    L = load_layout(SRC)
    assert L.fs == 48000 and abs(L.duration_s - 569.25) < 1e-6
    assert len(L.sentences) == 68 and len(L.chirps_s) == 16
    assert [s.idx for s in L.sentences if L.side(s.idx) == "train"] == list(range(35))
    assert [s.idx for s in L.sentences if L.side(s.idx) == "test"] == list(range(35, 68))
    assert L.block_chirps(4) == (L.chirps_s[8], L.chirps_s[9])
    assert sorted({s.block for s in L.sentences}) == list(range(8))
    for s in L.sentences:
        c1, c2 = L.block_chirps(s.block)
        assert c1 < s.start_s < s.end_s < c2
        assert s.text and s.item_id


@needs_data
def test_layout_is_frozen():
    L = load_layout(SRC)
    with pytest.raises(Exception):
        L.fs = 1  # type: ignore[misc]
    assert isinstance(L.sentences, tuple) and isinstance(L.chirps_s, tuple)
