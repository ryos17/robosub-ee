"""Source layout of ``speech_10min.wav`` and the train/test split (plan Task 2.1).

The source holds 68 sentences in 8 blocks; each block is framed by two
alignment chirps, so block ``b`` owns ``chirps_s[2b]`` and ``chirps_s[2b+1]``.
Blocks 0-3 are the train side, 4-7 the test side.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

__all__ = ["Sentence", "SourceLayout", "load_layout", "TRAIN_BLOCKS", "TEST_BLOCKS"]

TRAIN_BLOCKS = (0, 1, 2, 3)
TEST_BLOCKS = (4, 5, 6, 7)


@dataclass(frozen=True)
class Sentence:
    idx: int
    block: int
    start_s: float
    end_s: float
    item_id: str
    text: str


@dataclass(frozen=True)
class SourceLayout:
    fs: int
    duration_s: float
    sentences: tuple[Sentence, ...]
    chirps_s: tuple[float, ...]

    def block_chirps(self, b: int) -> tuple[float, float]:
        """Source onsets (s) of the two chirps framing block ``b``."""
        return (self.chirps_s[2 * b], self.chirps_s[2 * b + 1])

    def sentence(self, idx: int) -> Sentence:
        for s in self.sentences:
            if s.idx == idx:
                return s
        raise KeyError(idx)

    def side(self, idx: int) -> str:
        """``"train"`` for sentences in blocks 0-3, ``"test"`` otherwise."""
        return "train" if self.sentence(idx).block in TRAIN_BLOCKS else "test"

    @property
    def n_blocks(self) -> int:
        return len(self.chirps_s) // 2


def load_layout(json_path: str) -> SourceLayout:
    """Read ``speech_10min.json``. Block number = order of first appearance of the block name."""
    with open(json_path) as f:
        d = json.load(f)
    order: dict[str, int] = {}
    sents = []
    for u in sorted(d["utterances"], key=lambda u: u["idx"]):
        b = order.setdefault(u["block"], len(order))
        sents.append(Sentence(int(u["idx"]), b, float(u["start_s"]), float(u["end_s"]),
                              str(u["item_id"]), str(u["transcript"])))
    chirps = tuple(float(c) for c in d["alignment_chirps_s"])
    if len(chirps) != 2 * len(order):
        raise ValueError(f"{len(chirps)} chirps for {len(order)} blocks")
    return SourceLayout(int(d["fs"]), float(d["duration_s"]), tuple(sents), chirps)
