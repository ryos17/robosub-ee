import numpy as np
from scipy.signal import correlate, correlation_lags


class HydrophoneTDOAEstimator:
    """Estimate channel delays relative to one reference using cross-correlation."""

    def __init__(self, sample_rate, sound_speed, hydrophone_positions):
        self.sample_rate = float(sample_rate)
        self.sound_speed = float(sound_speed)
        self.hydrophone_positions = np.asarray(hydrophone_positions, dtype=float)

        if self.sample_rate <= 0 or self.sound_speed <= 0:
            raise ValueError("sample_rate and sound_speed must be positive.")
        if self.hydrophone_positions.ndim != 2 or self.hydrophone_positions.shape[1] != 3:
            raise ValueError("hydrophone_positions must have shape (hydrophones, 3).")

    def estimate_delay_samples(
        self,
        samples,
        reference_index=0,
        arrival_samples=None,
        search_radius_samples=2.0,
    ):
        """Return each channel's delay relative to the reference, in samples.

        Positive values mean the channel arrives later than the reference.
        The physical maximum delay for each pair restricts the correlation search,
        reducing cycle ambiguity for the narrow-band pinger.
        """
        samples = np.asarray(samples, dtype=float)
        hydrophone_count = self.hydrophone_positions.shape[0]
        if samples.ndim != 2 or samples.shape[0] != hydrophone_count:
            raise ValueError("samples must have one row per hydrophone.")
        if not 0 <= reference_index < hydrophone_count:
            raise ValueError("reference_index is outside the hydrophone array.")
        if search_radius_samples < 0:
            raise ValueError("search_radius_samples cannot be negative.")

        coarse_delays = None
        if arrival_samples is not None:
            arrival_samples = np.asarray(arrival_samples, dtype=float)
            if arrival_samples.shape != (hydrophone_count,):
                raise ValueError("arrival_samples must have one index per hydrophone.")
            coarse_delays = arrival_samples - arrival_samples[reference_index]

        delays = np.zeros(hydrophone_count, dtype=float)
        reference = samples[reference_index]

        for channel_index, signal in enumerate(samples):
            if channel_index == reference_index:
                continue

            max_delay = (
                np.linalg.norm(
                    self.hydrophone_positions[channel_index]
                    - self.hydrophone_positions[reference_index]
                )
                / self.sound_speed
                * self.sample_rate
            )
            cross_correlation = correlate(signal, reference, mode="full", method="fft")
            lags = correlation_lags(signal.size, reference.size, mode="full")
            allowed = np.abs(lags) <= max_delay
            if coarse_delays is not None:
                allowed &= np.abs(lags - coarse_delays[channel_index]) <= search_radius_samples
            candidate_indices = np.flatnonzero(allowed)
            if candidate_indices.size == 0:
                continue

            peak_index = candidate_indices[np.argmax(np.abs(cross_correlation[allowed]))]
            lag = float(lags[peak_index])

            # Parabolic interpolation provides a fractional-sample peak estimate.
            if 0 < peak_index < cross_correlation.size - 1:
                magnitudes = np.abs(cross_correlation[peak_index - 1 : peak_index + 2])
                denominator = magnitudes[0] - 2 * magnitudes[1] + magnitudes[2]
                if denominator != 0:
                    lag += 0.5 * (magnitudes[0] - magnitudes[2]) / denominator

            delays[channel_index] = lag

        return delays

    def estimate_delays(self, samples, reference_index=0, **kwargs):
        """Return channel delays relative to the reference, in seconds."""
        return self.estimate_delay_samples(samples, reference_index, **kwargs) / self.sample_rate

    def refine_delay_samples_phase(
        self,
        samples,
        frequency,
        coarse_delay_samples,
        reference_index=0,
    ):
        """Refine delays from tone phase, resolving cycle ambiguity coarsely.

        The phase at a single tone gives delay only modulo one tone period. The
        cross-correlation estimate selects the correct cycle for each channel.
        """
        samples = np.asarray(samples, dtype=float)
        hydrophone_count = self.hydrophone_positions.shape[0]
        coarse_delay_samples = np.asarray(coarse_delay_samples, dtype=float)

        if samples.ndim != 2 or samples.shape[0] != hydrophone_count:
            raise ValueError("samples must have one row per hydrophone.")
        if coarse_delay_samples.shape != (hydrophone_count,):
            raise ValueError("coarse_delay_samples must have one value per hydrophone.")
        if not 0 <= reference_index < hydrophone_count:
            raise ValueError("reference_index is outside the hydrophone array.")
        if not 0 < frequency < self.sample_rate / 2:
            raise ValueError("frequency must be between zero and the Nyquist frequency.")

        spectra = np.fft.rfft(samples, axis=1)
        frequency_bins = np.fft.rfftfreq(samples.shape[1], d=1 / self.sample_rate)
        bin_index = np.argmin(np.abs(frequency_bins - frequency))
        reference_spectrum = spectra[reference_index, bin_index]
        period_samples = self.sample_rate / frequency
        refined = np.zeros(hydrophone_count, dtype=float)

        for channel_index in range(hydrophone_count):
            if channel_index == reference_index:
                continue
            cross_spectrum = spectra[channel_index, bin_index] * np.conj(reference_spectrum)
            phase = np.angle(cross_spectrum)
            modulo_delay = -phase / (2 * np.pi * frequency) * self.sample_rate
            refined[channel_index] = modulo_delay + period_samples * np.round(
                (coarse_delay_samples[channel_index] - modulo_delay) / period_samples
            )

        return refined
