"""Build data/bench/thruster/speech_10min.{wav,json} + _transcript.tsv from the v1 bench.

speech_10min.wav is a byte-exact copy of v1/session/bubble.wav (9.49 min, 48 kHz / 24-bit,
68 LibriSpeech test-clean sentences in 8 blocks, a chirp at each block edge). The JSON and
TSV give every sentence's absolute start/end (s) and transcript, plus the chirp times.
Needs the v1 bench built first (uw_speech_enhancement/get_audio.py).
Run: python research/uw_thruster_denoising/scripts/make_speech_10min.py"""
import hashlib, json, os, shutil
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                 "uw_speech_enhancement", "data", "bench")
out = os.path.join(B, "thruster"); os.makedirs(out, exist_ok=True)
wav = os.path.join(out, "speech_10min.wav")
shutil.copyfile(os.path.join(B, "v1", "session", "bubble.wav"), wav)
s = json.load(open(os.path.join(B, "v1", "session", "bubble.json"))); fs = s["fs"]
rows, chirps = [], []
for b in s["blocks"]:
    blk = json.load(open(os.path.join(B, "v1", "blocks", f"{b['content_block']}.json")))
    off = b["start_sample"]
    chirps += [round((off + c["start"]) / fs, 4) for c in blk["chirps"]]
    for u in blk["utterances"]:
        rows.append(dict(idx=len(rows), start_s=round((off + u["start"]) / fs, 4),
                         end_s=round((off + u["end"]) / fs, 4), item_id=u["item_id"],
                         block=b["content_block"], transcript=u["transcript"]))
with open(os.path.join(out, "speech_10min_transcript.tsv"), "w") as f:
    f.write("idx\tstart_s\tend_s\titem_id\tblock\ttranscript\n")
    for r in rows:
        f.write("\t".join(str(r[k]) for k in ("idx", "start_s", "end_s", "item_id", "block", "transcript")) + "\n")
sha = hashlib.sha256(open(wav, "rb").read()).hexdigest()
json.dump(dict(file="speech_10min.wav", copied_from="v1/session/bubble.wav", sha256=sha, fs=fs,
               duration_s=569.25, n_utterances=len(rows), alignment_chirps_s=chirps, utterances=rows),
          open(os.path.join(out, "speech_10min.json"), "w"), indent=1)
print(f"{len(rows)} sentences, {len(chirps)} chirps, sha256 {sha}")
assert sha == "412c06981a9f2af52d44fc94ff5bce9c995922e938b0fd193cda65368c736a19", "bubble.wav differs from the reference build"
