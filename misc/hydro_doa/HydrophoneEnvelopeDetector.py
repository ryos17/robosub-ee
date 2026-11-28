# Import the tools used to calculate and inspect signal envelopes.
import numpy as np


# Envelope detector class
class HydrophoneEnvelopeDetector:

    def __init__(self, noise_sigma=6.0, envelope_window_samples=8, hold_samples=3):
        if noise_sigma <= 0:
            raise ValueError("noise_sigma must be positive.")
        if envelope_window_samples <= 0 or hold_samples <= 0:
            raise ValueError("Window and hold lengths must be positive.")

        self.noise_sigma = noise_sigma
        self.envelope_window_samples = envelope_window_samples
        self.hold_samples = hold_samples

    def calculate_envelope(self, filtered_samples):
        # Expect one row per hydrophone and one column per time sample.
        filtered_samples = np.asarray(filtered_samples, dtype=float)

        if filtered_samples.ndim != 2:
            raise ValueError(
                "filtered_samples must have shape (hydrophones, time_samples)."
            )

        # Trailing RMS is causal, so it cannot rise before a ping as a Hilbert
        # envelope can. The fixed window smooths individual waveform cycles.
        squared = filtered_samples**2
        cumulative = np.concatenate(
            [np.zeros((squared.shape[0], 1)), np.cumsum(squared, axis=1)], axis=1
        )
        sample_indices = np.arange(squared.shape[1])
        starts = np.maximum(0, sample_indices - self.envelope_window_samples + 1)
        counts = sample_indices - starts + 1
        sums = cumulative[:, sample_indices + 1] - cumulative[:, starts]
        return np.sqrt(sums / counts)

    def detect_arrival_samples(self, envelopes, noise_sample_count):
        # Expect one row per hydrophone and one column per time sample.
        envelopes = np.asarray(envelopes, dtype=float)

        if envelopes.ndim != 2:
            raise ValueError("envelopes must have shape (hydrophones, time_samples).")

        if not isinstance(noise_sample_count, (int, np.integer)) or not 0 < noise_sample_count < envelopes.shape[1]:
            raise ValueError("noise_sample_count must be an integer within the recording.")

        arrival_samples = np.empty(envelopes.shape[0], dtype=int)
        for channel_index, envelope in enumerate(envelopes):
            noise = envelope[:noise_sample_count]
            noise_median = np.median(noise)
            noise_mad = np.median(np.abs(noise - noise_median))
            noise_scale = 1.4826 * noise_mad
            # Handle a perfectly quiet simulated prefix without a zero threshold.
            threshold = noise_median + self.noise_sigma * max(noise_scale, np.finfo(float).eps)
            above = envelope[noise_sample_count:] > threshold
            sustained = np.convolve(
                above.astype(int), np.ones(self.hold_samples, dtype=int), mode="valid"
            )

            crossings = np.flatnonzero(sustained == self.hold_samples)
            if crossings.size == 0:
                raise ValueError(f"No arrival detected on channel {channel_index}.")

            arrival_samples[channel_index] = noise_sample_count + crossings[0]

        return arrival_samples
