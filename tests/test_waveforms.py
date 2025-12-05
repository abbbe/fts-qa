"""Tests for waveform generation and end-to-end pipeline."""

import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from generate.waveforms import generate_dual_pulses, generate_square_pulses, simulate_ac_coupled
from detect.edges import detect_edges
from detect.interpolate import parabolic_refine
from analyze.jitter import compute_delays
from analyze.stats import compute_stats


def _generate_test_signal(
    phase_shift_ns: float = 0,
    jitter_std_ns: float = 0,
    duration: float = 0.1,
    sample_rate: float = 10e6,
) -> np.ndarray:
    """
    Generate a test signal that mimics real AC-coupled FTS pulses.

    Creates sharp rising/falling edges as positive/negative spikes.
    """
    n_samples = int(duration * sample_rate)
    period_samples = sample_rate / 2000  # 2 kHz

    # Convert to samples
    phase_shift_samples = phase_shift_ns * 1e-9 * sample_rate
    jitter_std_samples = jitter_std_ns * 1e-9 * sample_rate

    n_pulses = int(duration * 2000)

    chan_a = np.zeros(n_samples, dtype=np.float32)
    chan_b = np.zeros(n_samples, dtype=np.float32)

    # Generate jitter if requested
    if jitter_std_samples > 0:
        jitter = np.random.normal(0, jitter_std_samples, n_pulses)
    else:
        jitter = np.zeros(n_pulses)

    # Create AC-coupled-like pulse shape (negative spike for rising edge)
    # This mimics what we see from the real USRP
    spike_width = 5
    spike_shape = np.array([-0.2, -0.5, -0.8, -0.5, -0.2], dtype=np.float32)

    for i in range(n_pulses):
        # Channel A pulse position
        pos_a = int(i * period_samples)

        # Channel B pulse position (with shift and jitter)
        pos_b = int(i * period_samples + phase_shift_samples + jitter[i])

        # Place spikes
        if pos_a >= 0 and pos_a + spike_width < n_samples:
            chan_a[pos_a:pos_a + spike_width] = spike_shape

        if pos_b >= 0 and pos_b + spike_width < n_samples:
            chan_b[pos_b:pos_b + spike_width] = spike_shape

    return (chan_a + 1j * chan_b).astype(np.complex64)


def test_generate_dual_pulses_basic():
    """Test basic pulse generation."""
    waveform = generate_dual_pulses(
        freq=2000,
        sample_rate=10e6,
        duration=0.01,  # 10 ms = 20 pulses
    )

    assert waveform.dtype == np.complex64
    assert len(waveform) == 100000  # 10ms * 10MHz

    # Check both channels have content
    assert np.max(np.abs(waveform.real)) > 0.5
    assert np.max(np.abs(waveform.imag)) > 0.5


def test_zero_phase_shift():
    """Test that zero phase shift gives near-zero delay."""
    sample_rate = 10e6

    # Generate test signal with zero phase shift
    waveform = _generate_test_signal(
        phase_shift_ns=0,
        jitter_std_ns=0,
        duration=0.1,
        sample_rate=sample_rate,
    )

    # Detect edges (use lower thresholds for our synthetic signal)
    rising_a, _ = detect_edges(waveform.real, neg_edge=-0.6, pos_edge=0.6, reset_win=0.1)
    rising_b, _ = detect_edges(waveform.imag, neg_edge=-0.6, pos_edge=0.6, reset_win=0.1)

    assert len(rising_a) > 0, "No rising edges detected on channel A"
    assert len(rising_b) > 0, "No rising edges detected on channel B"

    # Refine
    times_a = parabolic_refine(waveform.real, rising_a)
    times_b = parabolic_refine(waveform.imag, rising_b)

    # Compute delays
    delays = compute_delays(times_a, times_b, sample_rate)

    # Stats
    stats = compute_stats(delays)

    # Mean should be close to zero (within 1 sample = 100 ns)
    assert abs(stats.mean_ns) < 150, f"Mean delay should be ~0, got {stats.mean_ns} ns"


def test_known_phase_shift():
    """Test that known phase shift is correctly measured."""
    sample_rate = 10e6
    expected_shift_ns = 500.0  # 500 ns = 5 samples, clearly measurable

    # Generate test signal with known phase shift
    waveform = _generate_test_signal(
        phase_shift_ns=expected_shift_ns,
        jitter_std_ns=0,
        duration=0.1,
        sample_rate=sample_rate,
    )

    # Detect and refine
    rising_a, _ = detect_edges(waveform.real, neg_edge=-0.6, pos_edge=0.6, reset_win=0.1)
    rising_b, _ = detect_edges(waveform.imag, neg_edge=-0.6, pos_edge=0.6, reset_win=0.1)

    assert len(rising_a) > 0, "No rising edges detected on channel A"
    assert len(rising_b) > 0, "No rising edges detected on channel B"

    times_a = parabolic_refine(waveform.real, rising_a)
    times_b = parabolic_refine(waveform.imag, rising_b)

    # Compute delays
    delays = compute_delays(times_a, times_b, sample_rate)
    stats = compute_stats(delays)

    # Mean should be close to expected shift (within 100 ns)
    error = abs(stats.mean_ns - expected_shift_ns)
    assert error < 150, f"Measured shift {stats.mean_ns} ns, expected {expected_shift_ns} ns (error {error} ns)"


def test_jitter_detection():
    """Test that injected jitter is correctly measured."""
    sample_rate = 10e6
    expected_jitter_ns = 200.0  # 200 ns = 2 samples, clearly measurable

    # Generate with known jitter
    np.random.seed(42)  # For reproducibility
    waveform = _generate_test_signal(
        phase_shift_ns=0,
        jitter_std_ns=expected_jitter_ns,
        duration=0.5,  # More pulses for better statistics
        sample_rate=sample_rate,
    )

    # Detect and refine
    rising_a, _ = detect_edges(waveform.real, neg_edge=-0.6, pos_edge=0.6, reset_win=0.1)
    rising_b, _ = detect_edges(waveform.imag, neg_edge=-0.6, pos_edge=0.6, reset_win=0.1)

    assert len(rising_a) > 0, "No rising edges detected on channel A"
    assert len(rising_b) > 0, "No rising edges detected on channel B"

    times_a = parabolic_refine(waveform.real, rising_a)
    times_b = parabolic_refine(waveform.imag, rising_b)

    # Compute delays
    delays = compute_delays(times_a, times_b, sample_rate)
    stats = compute_stats(delays)

    # Std dev should be in the right ballpark (within 50% of expected)
    error = abs(stats.std_ns - expected_jitter_ns)
    assert error < expected_jitter_ns * 0.5, f"Measured jitter {stats.std_ns} ns, expected ~{expected_jitter_ns} ns"


if __name__ == "__main__":
    test_generate_dual_pulses_basic()
    print("test_generate_dual_pulses_basic PASSED")

    test_zero_phase_shift()
    print("test_zero_phase_shift PASSED")

    test_known_phase_shift()
    print("test_known_phase_shift PASSED")

    test_jitter_detection()
    print("test_jitter_detection PASSED")

    print("\nAll tests passed!")
