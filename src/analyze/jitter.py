"""
Jitter and delay calculations between channels.
"""

import numpy as np


def compute_delays(
    times_a: np.ndarray,
    times_b: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    """
    Compute time delays between corresponding edges on channels A and B.

    Assumes edges are already matched 1:1 (same number of edges, in order).

    Args:
        times_a: Edge times on channel A (in samples, float64)
        times_b: Edge times on channel B (in samples, float64)
        sample_rate: Sample rate in Hz (e.g., 10e6 for 10 MSps)

    Returns:
        Array of delays in seconds (B - A), positive means B is later
    """
    n = min(len(times_a), len(times_b))
    delays_samples = times_b[:n] - times_a[:n]
    return delays_samples / sample_rate


def compute_phase_error(
    delays: np.ndarray,
    pulse_freq: float,
) -> np.ndarray:
    """
    Convert delays to phase error at the pulse frequency.

    Args:
        delays: Time delays in seconds
        pulse_freq: Pulse frequency in Hz (e.g., 2000 for 2 kHz)

    Returns:
        Phase errors in degrees
    """
    return delays * pulse_freq * 360.0


def match_edges(
    times_a: np.ndarray,
    times_b: np.ndarray,
    sample_rate: float,
    max_delay_seconds: float = 0.0005,  # 500 us max delay
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Match edges between channels based on timing proximity.

    Handles cases where channels have different numbers of detected edges
    due to noise or missed detections.

    Args:
        times_a: Edge times on channel A (in samples)
        times_b: Edge times on channel B (in samples)
        sample_rate: Sample rate in Hz
        max_delay_seconds: Maximum allowed delay between matched edges

    Returns:
        Tuple of (matched_a, matched_b, delays) where:
        - matched_a: Matched edge times from channel A
        - matched_b: Matched edge times from channel B
        - delays: Time delays in seconds
    """
    max_delay_samples = max_delay_seconds * sample_rate

    matched_a = []
    matched_b = []

    j = 0
    for t_a in times_a:
        # Advance j to first candidate
        while j < len(times_b) and times_b[j] < t_a - max_delay_samples:
            j += 1

        # Check if there's a match within range
        if j < len(times_b) and abs(times_b[j] - t_a) < max_delay_samples:
            matched_a.append(t_a)
            matched_b.append(times_b[j])
            j += 1  # Move to next B edge

    matched_a = np.array(matched_a)
    matched_b = np.array(matched_b)
    delays = (matched_b - matched_a) / sample_rate

    return matched_a, matched_b, delays
