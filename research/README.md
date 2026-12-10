# Research

Research work for the RoboSub EE team — exploratory projects that aren't part
of the production vehicle firmware/hardware yet.

- **[`whisper_ivc/`](whisper_ivc/)** — underwater acoustic intervehicle
  communication: streaming hydrophone audio from the vehicle to the Orin and
  transcribing it live with Whisper, as a channel for one sub to "talk" to
  another. Working.
- **[`uw_thruster_denoising/`](uw_thruster_denoising/)** — the current pool
  work: the same 9.5 minutes of speech recorded clean and under the sub's own
  thruster noise at measured SNRs (−1.8 and −7.4 dB), for training and
  testing denoisers. Protocol, thruster PWM levels, the session log and the
  measurement scripts are in its `README.md`.

_Last updated: 2026-12-10_
