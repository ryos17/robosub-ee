"""uwsim: what is left of the pool channel simulator after the pool plan was dropped.

Only ``noise`` remains (noise bank, synthetic bubble/tonal noise, speech-band SNR
mixing ``mix_at_snr``); the thruster study builds its training mixtures from measured
IRs and recorded thruster noise instead of simulating the channel.
"""

from .noise import (  # noqa: F401
    NoiseBank,
    band_snr_db,
    bubble_noise,
    build_manifest,
    energy_vad,
    mix_at_snr,
)

__all__ = ["NoiseBank", "band_snr_db", "bubble_noise", "build_manifest", "energy_vad", "mix_at_snr"]
