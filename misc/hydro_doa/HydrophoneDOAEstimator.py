import numpy as np


class HydrophoneDOAEstimator:
    """Estimate a source direction from TDOA measurements and array geometry."""

    def __init__(self, sample_rate, sound_speed, hydrophone_positions):
        self.sample_rate = float(sample_rate)
        self.sound_speed = float(sound_speed)
        self.hydrophone_positions = np.asarray(hydrophone_positions, dtype=float)

        if self.sample_rate <= 0 or self.sound_speed <= 0:
            raise ValueError("sample_rate and sound_speed must be positive.")
        if (
            self.hydrophone_positions.ndim != 2
            or self.hydrophone_positions.shape[1] != 3
            or self.hydrophone_positions.shape[0] < 3
        ):
            raise ValueError("hydrophone_positions must have shape (at least 3, 3).")

    def estimate_direction(self, delay_samples, reference_index=0, elevation_sign=1):
        """Return a unit vector pointing from the array toward the source.

        Delays are in samples relative to ``reference_index``. For a planar
        array, elevation has a mirror ambiguity; ``elevation_sign`` selects
        which side of the array plane contains the source.
        """
        delays = np.asarray(delay_samples, dtype=float)
        count = self.hydrophone_positions.shape[0]
        if delays.shape != (count,):
            raise ValueError("delay_samples must have one value per hydrophone.")
        if not 0 <= reference_index < count:
            raise ValueError("reference_index is outside the hydrophone array.")
        if elevation_sign not in (-1, 1):
            raise ValueError("elevation_sign must be either -1 or 1.")

        # Simulator convention: delay_i - delay_ref =
        # -(position_i - position_ref) dot source_direction / sound_speed.
        offsets = self.hydrophone_positions - self.hydrophone_positions[reference_index]
        measured_projection = -self.sound_speed * delays / self.sample_rate
        measured_projection[reference_index] = 0.0
        direction, _, rank, _ = np.linalg.lstsq(offsets, measured_projection, rcond=None)

        if rank < 2:
            raise ValueError("Hydrophone positions do not constrain a unique bearing plane.")

        magnitude = np.linalg.norm(direction)
        if rank == 3:
            if magnitude == 0:
                raise ValueError("Delay measurements do not define a source direction.")
            return direction / magnitude

        # A planar array measures the projection into its plane. The missing
        # component has two possible signs; choose the requested side of the plane.
        if magnitude > 1:
            direction /= magnitude
            return direction

        _, _, right_vectors = np.linalg.svd(offsets, full_matrices=True)
        normal = right_vectors[-1]
        return direction + elevation_sign * np.sqrt(max(0.0, 1 - magnitude**2)) * normal

    def estimate_angles(self, delay_samples, reference_index=0, elevation_sign=1):
        """Return ``(azimuth, elevation)`` in radians."""
        direction = self.estimate_direction(
            delay_samples,
            reference_index=reference_index,
            elevation_sign=elevation_sign,
        )
        azimuth = np.arctan2(direction[1], direction[0])
        elevation = np.arctan2(direction[2], np.hypot(direction[0], direction[1]))
        return azimuth, elevation
