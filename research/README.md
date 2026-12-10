# Research

Research work for the RoboSub EE team — exploratory projects that aren't part
of the production vehicle firmware/hardware yet.

- **[`whisper_ivc/`](whisper_ivc/)** — underwater acoustic intervehicle
  communication: streaming hydrophone audio from the vehicle to the Orin and
  transcribing it live with Whisper, as a channel for one sub to "talk" to
  another. Working.
- **[`uw_thruster_denoising/`](uw_thruster_denoising/)** — the current pool
  work: speech recorded through the sub's four hydrophones with the thrusters
  off and at two thruster levels, used to compare a thruster-trained speech
  enhancer (TF-GridNet) with a thruster-adapted recognizer (Whisper LoRA) for
  hearing speech over the vehicle's own noise. Data preparation, evaluation,
  training, results and the OCEANS 2027 paper drafts are in that folder; see
  its `README.md`.

_Last updated: 2026-12-10_
