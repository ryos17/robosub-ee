"""Get the six pool-session WAVs ready: check LibriSpeech, build the bench if needed, verify SHA-256.

Runs the same on macOS, Linux and Windows, from the project root (``research/uw_speech_enhancement``)
in the ``uwse`` or ``uwse-session`` conda env::

    python scripts/get_audio.py               # check LibriSpeech, build data/bench/v1 if missing, verify
    python scripts/get_audio.py --download    # first download LibriSpeech dev-clean + test-clean (~0.7 GB)
    python scripts/get_audio.py --check-only  # verify the six files only; never build
    python scripts/get_audio.py --full        # also re-check every file listed in SHA256SUMS.txt

Steps:

1. If ``<bench>/session/speech.wav`` is missing, LibriSpeech ``dev-clean`` and ``test-clean``
   must be under ``data/librispeech/LibriSpeech/``. If they are not, the script prints the
   download commands for macOS/Linux (curl + tar) and Windows, or fetches them itself with
   ``--download`` (``scripts/fetch_librispeech.py``: urllib, MD5 check against OpenSLR, safe
   tar extraction).
2. It builds the bench with the two bench scripts (``make_playlists.py --plan pool`` then
   ``make_session_audio.py``), a few minutes on a CPU. It refuses to write into a bench folder
   that already has content but no ``session/speech.wav`` (a half-built or foreign bench):
   move that folder aside first. It never rebuilds a finished bench.
3. It checks the six session WAVs against the SHA-256 values below (the same values as in
   ``POOL_RECORDING/AUDIO_FILES.md``). Exit 0 only when all six match.

The build is deterministic from the same LibriSpeech files and package versions. A bench built
on another OS or CPU can still differ in the last bit of some 24-bit samples (floating-point
rounding), and then the hashes differ. If that happens, do not record with it: copy the whole
``data/bench/v1`` folder from the machine that built the reference bench instead.

Exit codes: 0 all six match; 1 a file is missing or differs; 2 LibriSpeech is missing;
3 the bench folder is partial and was not touched; 4 a build or download step failed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: SHA-256 of the six session files of data/bench/v1 (built 2026-11-19 on Windows; POOL_RECORDING/AUDIO_FILES.md)
EXPECTED: dict[str, str] = {
    "tone_1k.wav": "7504aa722350dbe89fd08fd4cb049276d1b38aec564fc15a92552c5d651c99b4",
    "sweeps.wav": "8f677f99c24e599abeeb2402d18ac5d858942898989048249996fdbe6cbfda0b",
    "pilot.wav": "a9d7fdacabbb727aecdf42a15054f639df7328729da9276bd053261ae7a9e29a",
    "speech.wav": "713aab642571db29af2ac4f31d671519b236d80dddf37311d3a067d4bd92bdc0",
    "anchor.wav": "5b0a52684b6173d81737ad281547cdcded9965b23048cbc5043f15ffb843e58e",
    "bubble.wav": "412c06981a9f2af52d44fc94ff5bce9c995922e938b0fd193cda65368c736a19",
}
#: SHA-256 of data/bench/v1/SHA256SUMS.txt (the 75-file bench manifest) as built
SUMS_SHA256 = "35bf3d9c2c8ad8167d1e37f1d33614df3d896bdd4fdfc90cd45dde8ede242c58"
SUBSETS = ("dev-clean", "test-clean")
OPENSLR = "https://www.openslr.org/resources/12"


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check_session_audio(session_dir: str | Path,
                        expected: dict[str, str] | None = None) -> list[tuple[str, str, str | None]]:
    """``(file, status, sha256)`` per expected file (default `EXPECTED`), status ``OK``, ``MISMATCH`` or
    ``MISSING``, sorted by name."""
    expected = EXPECTED if expected is None else expected
    out = []
    for name in sorted(expected):
        p = Path(session_dir) / name
        if not p.is_file():
            out.append((name, "MISSING", None))
            continue
        digest = sha256_file(p)
        out.append((name, "OK" if digest == expected[name].lower() else "MISMATCH", digest))
    return out


def check_sums_manifest(bench: str | Path, sums_sha256: str = SUMS_SHA256) -> tuple[bool | None, list[str]]:
    """(manifest hash matches or None if absent, files listed in SHA256SUMS.txt that are missing or differ)."""
    sums = Path(bench) / "SHA256SUMS.txt"
    if not sums.is_file():
        return None, []
    bad = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        p = Path(bench) / rel
        if not p.is_file() or sha256_file(p) != digest:
            bad.append(rel)
    return sha256_file(sums) == sums_sha256, bad


def librispeech_missing(root: str | Path) -> list[str]:
    """Subsets of `SUBSETS` found neither as ``<root>/LibriSpeech/<subset>`` nor ``<root>/<subset>``."""
    root = Path(root)
    return [s for s in SUBSETS if not ((root / "LibriSpeech" / s).is_dir() or (root / s).is_dir())]


def download_instructions(root: str | Path = "data/librispeech", subsets: tuple[str, ...] = SUBSETS) -> str:
    """Shell commands that fetch and unpack ``subsets`` into ``root`` (run from the project root)."""
    r = Path(root).as_posix()
    rw = r.replace("/", "\\")
    curl = "\n".join(f"  curl -L -O {OPENSLR}/{s}.tar.gz" for s in subsets)
    tar = "\n".join(f"  tar -xzf {s}.tar.gz" for s in subsets)
    curl_w = "\n".join(f"  curl.exe -L -O {OPENSLR}/{s}.tar.gz" for s in subsets)
    return (f"LibriSpeech {', '.join(subsets)} (OpenSLR 12, CC BY 4.0, about 0.7 GB) must be under {r}/LibriSpeech/.\n\n"
            f"Any OS, from the project root:\n  python scripts/get_audio.py --download\n\n"
            f"macOS / Linux (Terminal, from the project root):\n  mkdir -p {r} && cd {r}\n{curl}\n{tar}\n  cd -\n\n"
            f"Windows 10/11 (PowerShell, from the project root; curl.exe and tar ship with Windows):\n"
            f"  New-Item -ItemType Directory -Force {rw} | Out-Null; Push-Location {rw}\n{curl_w}\n{tar}\n"
            f"  Pop-Location\n\n"
            f"Each archive unpacks into LibriSpeech/<subset>/. The .tar.gz files can be deleted afterwards.")


def bench_state(bench: str | Path) -> str:
    """``built`` (session/speech.wav exists), ``absent`` (no folder, or an empty one) or ``partial``."""
    bench = Path(bench)
    if (bench / "session" / "speech.wav").is_file():
        return "built"
    if not bench.exists() or (bench.is_dir() and not any(bench.iterdir())):
        return "absent"
    return "partial"


def _run(argv: list[str]) -> None:
    print("+ " + " ".join(argv), flush=True)
    r = subprocess.run([sys.executable, *argv], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(4)


def build_bench(bench: Path, librispeech_root: Path) -> None:
    """``make_playlists.py --plan pool`` then ``make_session_audio.py`` (default, frozen settings)."""
    _run(["scripts/make_playlists.py", "--plan", "pool", "--librispeech-root", str(librispeech_root),
          "--out", str(bench)])
    _run(["scripts/make_session_audio.py", "--bench", str(bench)])


def download_librispeech(root: Path) -> int:
    spec = importlib.util.spec_from_file_location("uwse_fetch_librispeech", ROOT / "scripts" / "fetch_librispeech.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main([*SUBSETS, "--out", str(root)]))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 epilog="Exit 0 only when all six session files match their SHA-256.")
    ap.add_argument("--bench", type=Path, default=ROOT / "data" / "bench" / "v1")
    ap.add_argument("--librispeech-root", type=Path, default=ROOT / "data" / "librispeech")
    ap.add_argument("--download", action="store_true",
                    help="download and unpack LibriSpeech dev-clean and test-clean if they are missing (~0.7 GB)")
    ap.add_argument("--check-only", action="store_true", help="only verify the six files; never download or build")
    ap.add_argument("--full", action="store_true", help="also re-check every file listed in <bench>/SHA256SUMS.txt")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    bench = a.bench if a.bench.is_absolute() else (Path.cwd() / a.bench)
    ls_root = a.librispeech_root if a.librispeech_root.is_absolute() else (Path.cwd() / a.librispeech_root)
    frozen = {(ROOT / "data" / "bench" / n).resolve() for n in ("v0_s1", "v0_pilot")}
    if bench.resolve() in frozen:
        raise SystemExit(f"{bench} is a frozen S1 bench; the pool session uses data/bench/v1")
    state = bench_state(bench)
    if state != "built" and not a.check_only:
        if state == "partial":
            print(f"{bench} has files but no session/speech.wav: a partial or different bench. It was not "
                  "touched. Move it aside (or pass --bench <new folder>) and run this again.")
            return 3
        missing = librispeech_missing(ls_root)
        if missing and a.download:
            print(f"downloading LibriSpeech {', '.join(missing)} into {ls_root} ...", flush=True)
            if download_librispeech(ls_root) != 0:
                return 4
            missing = librispeech_missing(ls_root)
        if missing:
            print(f"LibriSpeech {', '.join(missing)} not found under {ls_root}.\n")
            try:
                shown = ls_root.resolve().relative_to(Path.cwd().resolve())
            except ValueError:
                shown = ls_root
            print(download_instructions(shown))
            return 2
        print(f"building {bench} (a few minutes, CPU) ...", flush=True)
        build_bench(bench, ls_root)

    session = bench / "session"
    rows = check_session_audio(session)
    for name, status, digest in rows:
        print(f"{status:8s} {name}" + (f"  {digest}" if status == "MISMATCH" else ""))
    bad = sum(status != "OK" for _, status, _ in rows)
    if a.full:
        ok, wrong = check_sums_manifest(bench)
        if ok is None:
            print("SHA256SUMS.txt: missing")
        else:
            print(f"SHA256SUMS.txt: manifest hash {'OK' if ok else 'DIFFERS (rebuilt bench?)'}; "
                  f"{len(wrong)} listed file(s) missing or different" + (f": {', '.join(wrong[:10])}" if wrong else ""))
    if bad:
        print(f"{bad} file(s) wrong: do not record with this audio. If the bench was built on another machine, "
              "copy data/bench/v1 from the machine that built the reference bench.")
        return 1
    print(f"All six files match. Audio is in {session}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
