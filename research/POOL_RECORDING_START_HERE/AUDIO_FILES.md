# Audio files to play underwater

All six files are mono, 48 kHz WAV, built from LibriSpeech by the bench scripts into
`research/uw_speech_enhancement/data/bench/v1/session/`. They are **not in git**: together they
are 354 MB, and `speech.wav` alone is over GitHub's 100 MB file limit. The build is
deterministic, so [`get_audio.ps1`](get_audio.ps1) rebuilds the same files and checks them
against the hashes below.

| File | Length | Content | Played in takes |
|---|---|---|---|
| `tone_1k.wav` | 1.0 min | 1 kHz sine at a fixed level | Level setting only (amp knob) |
| `sweeps.wav` | 1.0 min | 4 sine sweeps | `ref_sweeps`, `p1_sweeps`, `p3_sweeps`, `p6_sweeps` |
| `pilot.wav` | 2.7 min | 20 sentences, one per speaker, not in the test set | `ref_speech`, `pilot_speech` |
| `speech.wav` | 27.5 min | **The test set:** 200 sentences in 23 blocks, with sync chirps | `p1_speech`, `p3_speech`, `p6_speech` |
| `anchor.wav` | 1.2 min | The first block of the test set again (9 sentences) | `dryrun`, `p1_anchor`, `p3_anchor`, `p6_anchor` |
| `bubble.wav` | 9.5 min | 68 sentences for the bubble take | `p3bub_speech` |

Each speech file comes with a `.json` index (which sentence plays when). The session tools use
it to cut and score the recordings, so play the files only through `run_session.py take`,
never from a media player.

## SHA-256

```
7504aa722350dbe89fd08fd4cb049276d1b38aec564fc15a92552c5d651c99b4  session/tone_1k.wav
8f677f99c24e599abeeb2402d18ac5d858942898989048249996fdbe6cbfda0b  session/sweeps.wav
a9d7fdacabbb727aecdf42a15054f639df7328729da9276bd053261ae7a9e29a  session/pilot.wav
713aab642571db29af2ac4f31d671519b236d80dddf37311d3a067d4bd92bdc0  session/speech.wav
5b0a52684b6173d81737ad281547cdcded9965b23048cbc5043f15ffb843e58e  session/anchor.wav
412c06981a9f2af52d44fc94ff5bce9c995922e938b0fd193cda65368c736a19  session/bubble.wav
```

The full manifest of the bench is `data/bench/v1/SHA256SUMS.txt` (75 files). Its own SHA-256 is
`35bf3d9c2c8ad8167d1e37f1d33614df3d896bdd4fdfc90cd45dde8ede242c58`.

## Building them by hand

From `research/uw_speech_enhancement`, in the `uwse` environment, with LibriSpeech under
`data/librispeech`:

```
python scripts/make_playlists.py --plan pool --librispeech-root data/librispeech --out data/bench/v1
python scripts/make_session_audio.py --bench data/bench/v1
```
