"""Record one Daisy Seed board's two hydrophone channels to a WAV for one take (Linux or macOS).

Uses the ``stream_audio`` firmware reader in ``../whisper_ivc/daisy_stream.py``, which needs
POSIX serial-port control (``termios``/``fcntl``) and the ``cat`` command, so this runs on
the Linux capture machine (laptop or Orin) or on a Mac, never on Windows. Start it before
the take's file starts playing and stop it (Ctrl-C) after the file ends; ``--seconds``
stops it automatically.

    python scripts/record_daisy.py --board 376636603433 --seconds 1900 \
        --out sessions/2026-12-02_s2/raw/daisyA/s2_p1_speech_daisyA.wav

``python scripts/run_session.py daisy-cmds --session-dir ...`` prints these lines for
every take (both boards at once). An existing ``--out`` (or its sidecar) is never
overwritten: a redo goes to ``..._r2_<rec>.wav`` (``daisy-cmds --attempt 2``).

Finding the board. ``--board <USB serial>`` picks the board by its USB serial number:
on Linux through ``/dev/serial/by-id/*<serial>*``, and on macOS (and as a fallback on
Linux) through pyserial's port list, which reports each port's USB serial number (macOS
names the port ``/dev/cu.usbmodem...``). ``--port`` names the device directly, and
``--list-ports`` prints every serial port with its USB serial number and exits. With
neither ``--board`` nor ``--port`` the single connected Daisy is used.

Writes the WAV (2 channels, the board's rate, PCM_24) and ``<wav>.json`` with the
board, rate, sample count and the number of USB frame drops. A drop removes
samples, which shifts every later sample of that block; redo a take whose
sidecar shows ``dropped > 0`` if its QC in ``run_session.py check`` fails.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: USB manufacturer / product strings of the Daisy Seed's CDC port (Linux by-id: usb-Electrosmith_Daisy_Seed_...)
DAISY_TAGS = ("electrosmith", "daisy")


def record(batches, out: Path, rate_expected: int | None, seconds: float | None, stats: dict) -> dict:
    """Write ``(pcm (N, 2), rate, bits)`` batches to ``out`` until exhausted, ``seconds`` or Ctrl-C."""
    import soundfile as sf

    out.parent.mkdir(parents=True, exist_ok=True)
    f, rate, n, t0 = None, None, 0, time.monotonic()
    try:
        for pcm, r, _bits in batches:
            if f is None:
                if rate_expected and r != rate_expected:
                    raise SystemExit(f"board streams {r} Hz, expected {rate_expected}")
                rate = r
                f = sf.SoundFile(str(out), "w", samplerate=rate, channels=2, subtype="PCM_24")
            elif r != rate:
                raise SystemExit(f"rate changed mid-take ({rate} -> {r} Hz)")
            f.write(pcm)
            n += len(pcm)
            if seconds is not None and n >= seconds * rate:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if f is not None:
            f.close()
    return {"fs": rate, "n_samples": n, "seconds": n / rate if rate else 0.0,
            "dropped": int(stats.get("dropped", 0)), "wall_s": round(time.monotonic() - t0, 2)}


def refuse_overwrite(out: Path) -> None:
    """Never overwrite a take: a redo is a new file name (``..._r2_<rec>.wav``, run_session.py --attempt 2)."""
    side = out.with_suffix(out.suffix + ".json")
    if out.exists() or side.exists():
        raise SystemExit(f"{out} already exists; record a redo under its own name "
                         "(python scripts/run_session.py daisy-cmds ... --attempt 2 prints it)")


# ------------------------------------------------------------------ port discovery
def list_serial_ports() -> list[dict]:
    """Every serial port pyserial sees: ``device``, ``serial_number``, ``manufacturer``, ``product``."""
    try:
        from serial.tools import list_ports
    except ImportError:  # pragma: no cover - pyserial missing; daisy_stream needs it anyway
        return []
    return [{"device": p.device, "serial_number": p.serial_number or "", "manufacturer": p.manufacturer or "",
             "product": p.product or "", "description": p.description or ""} for p in list_ports.comports()]


def is_daisy(port: dict) -> bool:
    text = " ".join(str(port.get(k, "")) for k in ("manufacturer", "product", "description")).lower()
    return any(t in text for t in DAISY_TAGS)


def _prefer_callout(devs: list[str]) -> list[str]:
    """On macOS each port shows up as /dev/cu.X and /dev/tty.X; keep the cu. one (tty. waits for carrier)."""
    cu = [d for d in devs if "/cu." in d]
    return cu or devs


def port_for_board(board: str, by_id: list[str] | None = None, ports: list[dict] | None = None) -> str:
    """Serial device of the board with USB serial ``board``.

    Linux: ``/dev/serial/by-id/*<board>*`` (stable across replugs). Otherwise (macOS, or a Linux
    without by-id links): the pyserial port whose USB serial number equals ``board``, or whose
    device name contains it (macOS builds ``/dev/cu.usbmodem<serial><n>`` from it).
    """
    hits = by_id if by_id is not None else glob.glob(f"/dev/serial/by-id/*{board}*")
    if hits:
        return sorted(hits)[0]
    ports = list_serial_ports() if ports is None else ports
    b = board.lower()
    exact = [p["device"] for p in ports if p["serial_number"].lower() == b]
    named = [p["device"] for p in ports if b in p["device"].lower()]
    cands = _prefer_callout(list(dict.fromkeys(exact or named)))
    if len(cands) == 1:
        return cands[0]
    if not cands:
        seen = ", ".join(f"{p['device']} (serial {p['serial_number'] or '?'})" for p in ports) or "none"
        raise SystemExit(f"board {board} is not connected (serial ports: {seen}); "
                         "check the cable, or pass --port (see --list-ports)")
    raise SystemExit(f"board {board} matches several ports {cands}; pass --port")


def auto_port(by_id: list[str] | None = None, ports: list[dict] | None = None) -> str | None:
    """The single connected Daisy without ``--board``/``--port``; None defers to daisy_stream.find_port (Linux by-id)."""
    hits = by_id if by_id is not None else glob.glob("/dev/serial/by-id/usb-Electrosmith_Daisy_Seed*")
    if hits:
        return None  # Linux by-id names exist: daisy_stream.find_port also probes which board streams
    ports = list_serial_ports() if ports is None else ports
    cands = _prefer_callout([p["device"] for p in ports if is_daisy(p)])
    if len(cands) == 1:
        return cands[0]
    if not cands:
        raise SystemExit("no Daisy serial port found (see --list-ports)")
    raise SystemExit(f"{len(cands)} Daisy ports {cands}: pass --board <USB serial> or --port")


def print_ports() -> None:
    ports = list_serial_ports()
    if not ports:
        print("no serial ports found (is pyserial installed and the board plugged in?)")
    for p in ports:
        tag = "  <- Daisy" if is_daisy(p) else ""
        print(f"{p['device']}  serial={p['serial_number'] or '?'}  {p['manufacturer']} {p['product']}".rstrip() + tag)
    by_id = sorted(glob.glob("/dev/serial/by-id/*"))
    if by_id:
        print("\n/dev/serial/by-id:\n" + "\n".join(f"  {p}" for p in by_id))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 epilog="Linux ports: /dev/ttyACM* (/dev/serial/by-id/usb-Electrosmith_Daisy_Seed_*); "
                                        "macOS ports: /dev/cu.usbmodem*. Windows is not supported.")
    ap.add_argument("--board", default=None,
                    help="board USB serial (see daisy_stream.BOARDS), found on Linux and macOS; default: auto")
    ap.add_argument("--port", default=None,
                    help="serial device, overrides --board (e.g. /dev/ttyACM0 on Linux, /dev/cu.usbmodem3766366034331 "
                         "on macOS)")
    ap.add_argument("--list-ports", action="store_true", help="print the serial ports and their USB serials, then exit")
    ap.add_argument("--out", type=Path, default=None, help="output WAV (required unless --list-ports)")
    ap.add_argument("--rate", type=int, default=96000)
    ap.add_argument("--bits", type=int, default=24, choices=(16, 24))
    ap.add_argument("--seconds", type=float, default=None)
    a = ap.parse_args(argv)
    if a.list_ports:
        print_ports()
        return 0
    if a.out is None:
        ap.error("--out is required")
    refuse_overwrite(a.out)
    if sys.platform == "win32":
        raise SystemExit("record_daisy.py runs on Linux or macOS only (daisy_stream needs termios, fcntl and cat)")

    sys.path.insert(0, str(ROOT.parent / "whisper_ivc"))
    import daisy_stream as ds

    if a.port:
        port = a.port
    elif a.board:
        port = port_for_board(a.board)
    else:
        port = auto_port() or ds.find_port()
    stream = ds.Stream(port)
    stream.configure(rate=a.rate, bits=a.bits)
    time.sleep(0.5)  # let the firmware switch format before the first kept frame
    stats: dict = {}
    started = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"recording {port} -> {a.out} (Ctrl-C to stop)", flush=True)
    try:
        info = record(stream.batches(stats), a.out, a.rate, a.seconds, stats)
    finally:
        stream.close()
    info.update({"board": a.board, "port": port, "bits": a.bits, "started": started, "platform": sys.platform})
    a.out.with_suffix(a.out.suffix + ".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))
    if info["dropped"]:
        print(f"WARNING: {info['dropped']} frame drops; check the take's QC")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
