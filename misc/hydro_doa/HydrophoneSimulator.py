import numpy as np  # Arrays and math operations for the simulated signals.

class HydrophoneSimulator:

    def __init__(
        self,
        sample_rate,
        ping_freq,
        sound_speed,
        hydrophone_positions,
        ping_duration,
    ):
        # Save settings on the object so generate() can use them later.
        self.sample_rate = sample_rate  # Samples per second, in Hz.
        self.sound_speed = sound_speed  # Speed of sound through water, in m/s.
        self.ping_freq = ping_freq  # Simulated tone frequency, in Hz.
        
        # Convert positions to numbers: one [x, y, z] row per hydrophone.
        self.hydrophone_positions = np.asarray(hydrophone_positions, dtype=float)
        self.ping_duration = ping_duration  # Tone burst duration, in seconds.

    def generate(self, num_samples, azimuth, elevation):
        # Time, in seconds, for every sample in the recording.
        time = np.arange(num_samples) / self.sample_rate

        # Convert source angles (radians) into a unit vector pointing to the source.
        # Coordinate convention: x forward, y sideways, and z upward.
        direction = np.array([
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ])

        # Project positions along the source direction, then convert distance to time.
        delays = -(self.hydrophone_positions @ direction) / self.sound_speed
        # Shift all arrival times together so the earliest ping starts at time zero.
        arrival_times = delays - np.min(delays)

        # Allocate one row per hydrophone and one column per time sample.
        samples = np.empty((len(self.hydrophone_positions), num_samples))
        for i, arrival_time in enumerate(arrival_times):
            # Time measured from this hydrophone's ping arrival.
            local_time = time - arrival_time
            # Keep the tone only during the configured ping; use zero outside it.
            active = (local_time >= 0) & (local_time < self.ping_duration)
            samples[i, :] = np.where(
                active,
                # Sine wave for the active portion of this channel's recording.
                np.sin(2 * np.pi * self.ping_freq * local_time),
                0.0,
            )

        return samples  # Shape: (number of hydrophones, num_samples).
