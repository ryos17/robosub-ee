"""The pool-session tools run in the light ``uwse-session`` env (environment-session.yml).

That env has no torch, torchaudio, whisper, transformers, speechbrain, peft, DeepFilterNet,
pyroomacoustics, nara_wpe, pystoi, pesq, jiwer or matplotlib. Here those packages are blocked
with a ``sys.meta_path`` finder in a fresh interpreter, and every session script must still
import and print its ``--help``, and every package module on the session path must import.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: top-level packages that are NOT in environment-session.yml
HEAVY = ("torch", "torchaudio", "whisper", "transformers", "speechbrain", "peft", "df", "pyroomacoustics",
         "nara_wpe", "pystoi", "pesq", "jiwer", "matplotlib", "accelerate", "numba")

#: scripts the pool day and its desk preparation need (playback PC and capture machine)
SESSION_SCRIPTS = ("get_audio", "fetch_librispeech", "make_playlists", "make_session_audio", "run_session",
                   "record_daisy", "import_recording", "make_score_manifest", "analyze_session", "mix_real_noise")

#: package modules those scripts reach, imported directly as well
SESSION_MODULES = ("uwse.audio", "uwse.bench", "uwse.bench.session", "uwse.bench.ingest", "uwse.bench.postsession",
                   "uwse.bench.snr", "uwse.evaluation", "uwse.evaluation.align", "uwse.evaluation.normalize",
                   "uwse.uwsim.noise", "uwse.irtools")

_CHILD = r"""
import importlib, importlib.abc, io, json, runpy, sys, contextlib
HEAVY = set(json.loads(sys.argv[1]))
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in HEAVY:
            raise ImportError('blocked in the light-env test: ' + name)
        return None
sys.meta_path.insert(0, Block())
sys.path.insert(0, sys.argv[2])
res = {}
try:
    import torch  # noqa: F401
    res['__blocker__'] = 'torch imported'
except ImportError:
    res['__blocker__'] = 'ok'
for m in json.loads(sys.argv[4]):
    try:
        importlib.import_module(m)
        res[m] = 'ok'
    except BaseException as e:
        res[m] = f'{type(e).__name__}: {e}'
for s in json.loads(sys.argv[3]):
    out = io.StringIO()
    sys.argv[:] = [s, '--help']
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(s, run_name='__main__')
        res[s] = 'no exit'
    except SystemExit as e:
        res[s] = 'ok' if (e.code in (0, None) and 'usage' in out.getvalue()) else f'exit {e.code}'
    except BaseException as e:
        res[s] = f'{type(e).__name__}: {e}'
loaded = sorted(k for k in sys.modules if k.split('.')[0] in HEAVY)
res['__heavy_loaded__'] = loaded
print('RESULT ' + json.dumps(res))
"""


def test_session_tools_import_without_heavy_packages():
    scripts = [str(ROOT / "scripts" / f"{s}.py") for s in SESSION_SCRIPTS]
    r = subprocess.run([sys.executable, "-c", _CHILD, json.dumps(HEAVY), str(ROOT), json.dumps(scripts),
                        json.dumps(SESSION_MODULES)], cwd=ROOT, capture_output=True, text=True, timeout=600)
    line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
    assert line is not None, r.stderr[-2000:]
    res = json.loads(line[len("RESULT "):])
    assert res.pop("__blocker__") == "ok"
    assert res.pop("__heavy_loaded__") == []
    failed = {k: v for k, v in res.items() if v != "ok"}
    assert not failed, failed
    assert len(res) == len(SESSION_SCRIPTS) + len(SESSION_MODULES)


def test_environment_session_yml_lists_what_the_tools_import():
    """environment-session.yml has the session tools' third-party imports and none of the blocked ones."""
    text = (ROOT / "environment-session.yml").read_text(encoding="utf-8")
    deps = {ln.strip().lstrip("- ").split("=")[0].split("<")[0].split(">")[0].strip().lower()
            for ln in text.splitlines() if ln.strip().startswith("- ")}
    for need in ("python", "numpy", "scipy", "soundfile", "sounddevice", "pyserial", "tqdm", "pyyaml", "pytest"):
        assert need in deps, need
    assert not deps & {h.lower() for h in HEAVY} and "openai-whisper" not in deps
    assert "name: uwse-session" in text and "download.pytorch.org" not in text
