import argparse

import numpy as np

from HydrophoneBandpassFilter import HydrophoneBandpassFilter
from HydrophoneDOAEstimator import HydrophoneDOAEstimator
from HydrophoneEnvelopeDetector import HydrophoneEnvelopeDetector
from HydrophoneGate import HydrophoneGate
from HydrophoneSimulator import HydrophoneSimulator
from HydrophoneTDOAEstimator import HydrophoneTDOAEstimator


POSITIONS = np.array(
    [
        [0.05, 0.0, 0.0],
        [-0.05, 0.0, 0.0],
        [0.0, 0.05, 0.0],
        [0.0, -0.05, 0.0],
    ]
)
SAMPLE_RATE = 96_000
PING_DURATION = 0.01
PING_FREQUENCY = 25_000
SOUND_SPEED = 1500
PADDING_SAMPLES = int(0.01 * SAMPLE_RATE)
NOISE_TYPES = ("none", "gaussian", "uniform", "impulsive")


def make_noise(rng, shape, noise_type):
    noise_std = 0.05
    if noise_type == "gaussian":
        return rng.normal(0, noise_std, shape)
    if noise_type == "uniform":
        limit = np.sqrt(3) * noise_std
        return rng.uniform(-limit, limit, shape)
    if noise_type == "impulsive":
        noise = rng.normal(0, noise_std / 2, shape)
        impulses = rng.random(shape) < 0.001
        return noise + impulses * rng.choice((-0.5, 0.5), size=shape)
    return np.zeros(shape)


def run_case(azimuth_degrees, elevation_degrees, noise_type):
    azimuth = np.radians(azimuth_degrees)
    elevation = np.radians(elevation_degrees)
    direction = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )

    simulator = HydrophoneSimulator(
        sample_rate=SAMPLE_RATE,
        ping_freq=PING_FREQUENCY,
        sound_speed=SOUND_SPEED,
        hydrophone_positions=POSITIONS,
        ping_duration=PING_DURATION,
    )
    samples = simulator.generate(
        num_samples=2000,
        azimuth=azimuth,
        elevation=elevation,
    )
    samples = np.pad(
        samples,
        ((0, 0), (PADDING_SAMPLES, PADDING_SAMPLES)),
    )
    samples += make_noise(np.random.default_rng(7), samples.shape, noise_type)

    signal_filter = HydrophoneBandpassFilter(
        sample_rate=SAMPLE_RATE,
        low_cutoff=25_000,
        high_cutoff=40_000,
    )
    filtered_samples = signal_filter.filter(samples)

    detector = HydrophoneEnvelopeDetector(noise_sigma=6.0)
    envelopes = detector.calculate_envelope(filtered_samples)
    arrival_samples = detector.detect_arrival_samples(
        envelopes,
        noise_sample_count=PADDING_SAMPLES,
    )

    expected_delays = -(POSITIONS @ direction) / SOUND_SPEED
    expected_relative_samples = (
        expected_delays - expected_delays[0]
    ) * SAMPLE_RATE
    measured_relative_samples = arrival_samples - arrival_samples[0]
    if not np.all(np.abs(measured_relative_samples - expected_relative_samples) <= 2):
        raise AssertionError(
            f"Arrival check failed: measured {measured_relative_samples}, "
            f"expected {expected_relative_samples} samples."
        )

    gated_samples = HydrophoneGate().apply(
        filtered_samples,
        arrival_samples,
        ping_length_samples=int(PING_DURATION * SAMPLE_RATE),
        pre_samples=10,
    )
    tdoa_estimator = HydrophoneTDOAEstimator(
        sample_rate=SAMPLE_RATE,
        sound_speed=SOUND_SPEED,
        hydrophone_positions=POSITIONS,
    )
    coarse_delays = tdoa_estimator.estimate_delay_samples(
        gated_samples,
        reference_index=0,
        arrival_samples=arrival_samples,
    )
    phase_delays = tdoa_estimator.refine_delay_samples_phase(
        gated_samples,
        frequency=PING_FREQUENCY,
        coarse_delay_samples=coarse_delays,
        reference_index=0,
    )
    if not np.all(np.abs(coarse_delays - expected_relative_samples) <= 2.5):
        raise AssertionError(
            f"Cross-correlation check failed: estimated {coarse_delays}, "
            f"expected {expected_relative_samples} samples."
        )
    if not np.all(np.abs(phase_delays - expected_relative_samples) <= 1.5):
        raise AssertionError(
            f"Phase-delay check failed: estimated {phase_delays}, "
            f"expected {expected_relative_samples} samples."
        )

    doa = HydrophoneDOAEstimator(
        sample_rate=SAMPLE_RATE,
        sound_speed=SOUND_SPEED,
        hydrophone_positions=POSITIONS,
    )
    estimated_direction = doa.estimate_direction(
        phase_delays,
        reference_index=0,
        elevation_sign=1,
    )
    estimated_azimuth, estimated_elevation = doa.estimate_angles(
        phase_delays,
        reference_index=0,
        elevation_sign=1,
    )
    angular_error = np.degrees(
        np.arccos(np.clip(np.dot(estimated_direction, direction), -1.0, 1.0))
    )
    if angular_error > 3.0:
        raise AssertionError(
            f"DOA check failed: angular error {angular_error:.2f} degrees, "
            f"estimated {estimated_direction}, expected {direction}."
        )

    return arrival_samples, coarse_delays, phase_delays, estimated_direction, (
        estimated_azimuth,
        estimated_elevation,
    )


parser = argparse.ArgumentParser(description="Run hydrophone DOA simulation checks.")
parser.add_argument("--noise", choices=NOISE_TYPES, default="gaussian")
parser.add_argument(
    "--sweep",
    action="store_true",
    help="Test several source directions with every noise model.",
)
args = parser.parse_args()

if args.sweep:
    cases = [
        (azimuth, elevation, noise)
        for azimuth, elevation in ((0, 0), (45, 0), (90, 0), (135, 0), (30, 20), (-90, 20))
        for noise in NOISE_TYPES
    ]
else:
    cases = [(0, 0, args.noise)]

for azimuth, elevation, noise in cases:
    arrivals, coarse, refined, direction, angles = run_case(azimuth, elevation, noise)
    print(
        f"az={azimuth:>4} deg, el={elevation:>2} deg, noise={noise:<9} "
        f"arrivals={arrivals}, tdoa={np.round(coarse, 3)}, "
        f"phase={np.round(refined, 3)}, direction={np.round(direction, 4)}, "
        f"estimated_angles_deg={np.round(np.degrees(angles), 2)}"
    )

print(f"Passed {len(cases)} cases.")
