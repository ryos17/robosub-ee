"""Cut paths in align.jsonl and the score manifests survive a move between macOS, Linux and Windows."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from uwse import audio

REL = "data/real/v1_s9/wav/u1.wav"


def _project(tmp_path, monkeypatch):
    root = (tmp_path / "proj").resolve()
    p = root / REL
    p.parent.mkdir(parents=True)
    audio.save(str(p), np.zeros(160), 16000, subtype="FLOAT")
    monkeypatch.setattr(audio, "PROJECT_ROOT", root)
    return root, p


def test_portable_path_inside_and_outside(tmp_path, monkeypatch):
    root, p = _project(tmp_path, monkeypatch)
    assert audio.portable_path(p) == REL  # project-relative, posix
    outside = tmp_path / "x.wav"
    assert audio.portable_path(outside) == str(outside)  # outside the project: unchanged
    monkeypatch.chdir(root)
    assert audio.portable_path(Path("data") / "real" / "v1_s9" / "wav" / "u1.wav") == REL


def test_find_path_foreign_forms(tmp_path, monkeypatch):
    root, p = _project(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)  # not the project root: relative rows are found via PROJECT_ROOT
    forms = [
        REL,  # relative posix (as written now)
        REL.replace("/", "\\"),  # relative, written on Windows
        "/Users/someone/repos/robosub-ee/research/uw_speech_enhancement/" + REL,  # absolute, macOS
        "C:\\Users\\someone\\robosub-ee\\research\\uw_speech_enhancement\\" + REL.replace("/", "\\"),  # Windows
    ]
    for f in forms:
        got = audio.find_path(f)
        assert Path(got).resolve() == p.resolve(), (f, got)
        x, fs = audio.load(f)
        assert fs == 16000 and x.size == 160
    assert audio.find_path(str(p)) == str(p)  # an existing path is returned as is
    missing = os.path.join("nowhere", "else.wav")
    assert audio.find_path(missing) == missing
