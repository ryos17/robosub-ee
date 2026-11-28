import numpy as np


class HydrophoneGate:
    """Keep a sample window around each hydrophone's detected arrival."""

    def apply(
        self,
        samples,
        arrival_samples,
        ping_length_samples,
        pre_samples=10,
        post_samples=0,
    ):
        """Return a copy with samples outside each channel's gate set to zero.

        The gate for a channel runs from ``arrival - pre_samples`` up to, but
        not including, ``arrival + ping_length_samples + post_samples``.
        Indices are clipped to the recording boundaries. Original sample
        positions are preserved, so inter-channel arrival offsets remain intact.
        """
        samples = np.asarray(samples)
        if samples.ndim != 2:
            raise ValueError("samples must have shape (hydrophones, time_samples).")

        arrivals = np.asarray(arrival_samples)
        if arrivals.ndim != 1 or arrivals.size != samples.shape[0]:
            raise ValueError("arrival_samples must have one index per hydrophone.")
        if not np.issubdtype(arrivals.dtype, np.integer):
            raise ValueError("arrival_samples must contain integer sample indices.")
        if ping_length_samples <= 0:
            raise ValueError("ping_length_samples must be positive.")
        if pre_samples < 0 or post_samples < 0:
            raise ValueError("pre_samples and post_samples cannot be negative.")

        gated_samples = np.zeros_like(samples)
        recording_length = samples.shape[1]

        for channel_index, arrival in enumerate(arrivals):
            start = max(0, int(arrival) - pre_samples)
            end = min(
                recording_length,
                int(arrival) + ping_length_samples + post_samples,
            )
            if start < end:
                gated_samples[channel_index, start:end] = samples[channel_index, start:end]

        return gated_samples
