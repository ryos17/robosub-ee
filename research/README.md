# Research

Research work for the RoboSub EE team — exploratory projects that aren't part
of the production vehicle firmware/hardware yet.

- **[`whisper_ivc/`](whisper_ivc/)** — underwater acoustic intervehicle
  communication: streaming hydrophone audio from the vehicle to the Orin and
  transcribing it live with Whisper, as a channel for one sub to "talk" to
  another. Working.
- **[`uw_speech_enhancement/`](uw_speech_enhancement/)** — sim-to-real speech
  enhancement and Whisper adaptation for hydrophone speech: an underwater
  channel simulator (`uwsim`), fine-tuned front ends and a LoRA-adapted
  Whisper (C8), a no-speech gate against invented words, and the protocol
  and tooling for the pool recording session. Simulation results only so far;
  see its `README.md` and `FINDINGS.md`.
  **Recording in the pool? Start at
  [`uw_speech_enhancement/POOL_RECORDING/`](uw_speech_enhancement/POOL_RECORDING/):**
  what to play underwater, what to record, the 18 takes in order, and the
  commands for the day on macOS, Linux and Windows.

- **[`uw_thruster_denoising/`](uw_thruster_denoising/)** — the current pool
  work: the same 9.5 minutes of speech recorded clean and under the sub's own
  thruster noise at measured SNRs (−1.8 and −7.4 dB so far), for training and
  testing denoisers. Protocol, thruster PWM levels, the session log and the
  measurement scripts are in its `README.md`.

_Last updated: 2026-12-09_
