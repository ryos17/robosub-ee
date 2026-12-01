"""scripts/get_audio.py (session-audio check and build) and record_daisy.py port discovery."""

import hashlib
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"t_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GA = _load("get_audio")


def test_expected_hashes_match_audio_files_md():
    """The hashes hard-coded in get_audio.py are the ones published in POOL_RECORDING/AUDIO_FILES.md."""
    md = (ROOT / "POOL_RECORDING" / "AUDIO_FILES.md").read_text(encoding="utf-8")
    pub = dict((name, h) for h, name in re.findall(r"^([0-9a-f]{64})  session/(\S+\.wav)$", md, re.M))
    assert pub == GA.EXPECTED
    assert GA.SUMS_SHA256 in md


def test_check_session_audio_ok_mismatch_missing(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"alpha")
    (tmp_path / "b.wav").write_bytes(b"beta")
    expected = {"a.wav": hashlib.sha256(b"alpha").hexdigest(),
                "b.wav": hashlib.sha256(b"not beta").hexdigest(),
                "c.wav": "0" * 64}
    rows = GA.check_session_audio(tmp_path, expected)
    assert [(n, s) for n, s, _ in rows] == [("a.wav", "OK"), ("b.wav", "MISMATCH"), ("c.wav", "MISSING")]
    assert rows[1][2] == hashlib.sha256(b"beta").hexdigest() and rows[2][2] is None
    assert GA.sha256_file(tmp_path / "a.wav") == expected["a.wav"]


def test_check_sums_manifest(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "f.bin").write_bytes(b"data")
    sums = f"{hashlib.sha256(b'data').hexdigest()}  x/f.bin\n{'0' * 64}  gone.txt\n"
    (tmp_path / "SHA256SUMS.txt").write_text(sums, encoding="utf-8", newline="\n")
    ok, bad = GA.check_sums_manifest(tmp_path, hashlib.sha256(sums.encode()).hexdigest())
    assert ok is True and bad == ["gone.txt"]
    assert GA.check_sums_manifest(tmp_path / "x") == (None, [])


def test_main_checks_bench_and_refuses_partial(tmp_path, capsys, monkeypatch):
    bench = tmp_path / "bench"
    (bench / "session").mkdir(parents=True)
    for name in GA.EXPECTED:
        (bench / "session" / name).write_bytes(name.encode())
    monkeypatch.setattr(GA, "EXPECTED", {n: hashlib.sha256(n.encode()).hexdigest() for n in GA.EXPECTED})
    assert GA.bench_state(bench) == "built"
    assert GA.main(["--bench", str(bench)]) == 0
    assert capsys.readouterr().out.count("OK ") == 6
    (bench / "session" / "anchor.wav").write_bytes(b"changed")
    assert GA.main(["--bench", str(bench), "--check-only"]) == 1
    assert "MISMATCH anchor.wav" in capsys.readouterr().out

    partial = tmp_path / "partial"
    (partial / "selection").mkdir(parents=True)
    assert GA.bench_state(partial) == "partial" and GA.bench_state(tmp_path / "none") == "absent"
    assert GA.main(["--bench", str(partial), "--librispeech-root", str(tmp_path)]) == 3
    assert list(partial.iterdir()) == [partial / "selection"]  # untouched


def test_missing_librispeech_prints_commands(tmp_path, capsys):
    assert GA.librispeech_missing(tmp_path) == ["dev-clean", "test-clean"]
    (tmp_path / "LibriSpeech" / "dev-clean").mkdir(parents=True)
    assert GA.librispeech_missing(tmp_path) == ["test-clean"]
    assert GA.main(["--bench", str(tmp_path / "newbench"), "--librispeech-root", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "curl -L -O https://www.openslr.org/resources/12/test-clean.tar.gz" in out
    assert "curl.exe -L -O" in out and "tar -xzf dev-clean.tar.gz" in out
    assert not (tmp_path / "newbench").exists()


# ------------------------------------------------------------------ record_daisy.py port discovery
RD = _load("record_daisy")
MAC_PORTS = [
    {"device": "/dev/cu.usbmodem3766366034331", "serial_number": "376636603433", "manufacturer": "Electrosmith",
     "product": "Daisy Seed Built In", "description": "Daisy Seed Built In"},
    {"device": "/dev/tty.usbmodem3766366034331", "serial_number": "376636603433", "manufacturer": "Electrosmith",
     "product": "Daisy Seed Built In", "description": "Daisy Seed Built In"},
    {"device": "/dev/cu.usbmodem376C365734331", "serial_number": "376C36573433", "manufacturer": "Electrosmith",
     "product": "Daisy Seed Built In", "description": "Daisy Seed Built In"},
    {"device": "/dev/cu.Bluetooth-Incoming-Port", "serial_number": "", "manufacturer": "", "product": "",
     "description": "n/a"},
]


def test_port_for_board_linux_by_id_and_macos():
    lin = ["/dev/serial/by-id/usb-Electrosmith_Daisy_Seed_Built_In_376636603433-if00"]
    assert RD.port_for_board("376636603433", by_id=lin, ports=[]) == lin[0]
    # macOS: no by-id links; match the USB serial, prefer the cu. callout device
    assert RD.port_for_board("376636603433", by_id=[], ports=MAC_PORTS) == "/dev/cu.usbmodem3766366034331"
    assert RD.port_for_board("376c36573433", by_id=[], ports=MAC_PORTS) == "/dev/cu.usbmodem376C365734331"
    with pytest.raises(SystemExit, match="not connected"):
        RD.port_for_board("000000000000", by_id=[], ports=MAC_PORTS)


def test_auto_port():
    assert RD.auto_port(by_id=["/dev/serial/by-id/usb-Electrosmith_Daisy_Seed_x"], ports=[]) is None
    assert RD.auto_port(by_id=[], ports=MAC_PORTS[:2] + MAC_PORTS[3:]) == "/dev/cu.usbmodem3766366034331"
    with pytest.raises(SystemExit, match="2 Daisy ports"):
        RD.auto_port(by_id=[], ports=MAC_PORTS)
    with pytest.raises(SystemExit, match="no Daisy"):
        RD.auto_port(by_id=[], ports=MAC_PORTS[3:])


def test_record_daisy_needs_out(capsys):
    with pytest.raises(SystemExit):
        RD.main([])
    assert "--out is required" in capsys.readouterr().err
