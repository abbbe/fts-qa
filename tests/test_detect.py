"""Tests for edge detection module."""

import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from detect.edges import detect_edges
from detect.interpolate import parabolic_refine


def test_detect_edges_basic():
    """Test basic edge detection on synthetic signal."""
    # Create a simple pulse signal
    n = 10000
    signal = np.zeros(n, dtype=np.float32)

    # Add some pulses at known positions
    pulse_positions = [1000, 3000, 5000, 7000, 9000]

    for pos in pulse_positions:
        # Simulate AC-coupled pulse: negative spike (rising edge), positive spike (falling edge)
        if pos + 100 < n:
            # Rising edge: sharp negative spike
            signal[pos:pos+5] = -0.7

            # Return to zero
            signal[pos+5:pos+50] = 0.0

            # Falling edge: sharp positive spike
            signal[pos+50:pos+55] = 0.7

            # Return to zero
            signal[pos+55:pos+100] = 0.0

    rising, falling = detect_edges(signal)

    # Should detect 5 rising and 5 falling edges
    assert len(rising) == 5, f"Expected 5 rising edges, got {len(rising)}"
    assert len(falling) == 5, f"Expected 5 falling edges, got {len(falling)}"

    # Check positions are approximately correct (within a few samples)
    for i, pos in enumerate(pulse_positions):
        assert abs(rising[i] - pos) < 5, f"Rising edge {i} at wrong position"
        assert abs(falling[i] - (pos + 50)) < 5, f"Falling edge {i} at wrong position"


def test_parabolic_refine():
    """Test parabolic interpolation provides sub-sample accuracy."""
    # Create a signal with a peak at fractional position
    n = 100
    signal = np.zeros(n, dtype=np.float32)

    # Parabola centered at 50.3
    for i in range(45, 56):
        signal[i] = -((i - 50.3) ** 2) + 10

    # Detect peak (integer index)
    peak_idx = np.argmax(signal)
    assert peak_idx == 50, f"Peak should be at 50, got {peak_idx}"

    # Refine
    refined = parabolic_refine(signal, np.array([peak_idx]))

    # Should be close to 50.3
    assert abs(refined[0] - 50.3) < 0.1, f"Refined position should be ~50.3, got {refined[0]}"


def test_detect_edges_no_false_triggers():
    """Test that noise below threshold doesn't trigger edges."""
    n = 10000
    # Noise well below threshold (0.1 stddev won't exceed 0.6V threshold)
    np.random.seed(42)
    signal = np.random.randn(n).astype(np.float32) * 0.1

    rising, falling = detect_edges(signal)

    assert len(rising) == 0, f"Should have no rising edges in noise, got {len(rising)}"
    assert len(falling) == 0, f"Should have no falling edges in noise, got {len(falling)}"


def test_detect_edges_hysteresis():
    """Test that hysteresis prevents multiple triggers on same edge."""
    n = 1000
    signal = np.zeros(n, dtype=np.float32)

    # Create a signal that crosses threshold multiple times rapidly
    # (simulating noise on an edge)
    signal[100:105] = -0.7
    signal[105:110] = -0.5  # Below threshold but not back to zero
    signal[110:115] = -0.7
    signal[115:200] = 0.0

    rising, falling = detect_edges(signal)

    # Should only trigger once due to hysteresis
    assert len(rising) == 1, f"Hysteresis should prevent multiple triggers, got {len(rising)}"


if __name__ == "__main__":
    test_detect_edges_basic()
    print("test_detect_edges_basic PASSED")

    test_parabolic_refine()
    print("test_parabolic_refine PASSED")

    test_detect_edges_no_false_triggers()
    print("test_detect_edges_no_false_triggers PASSED")

    test_detect_edges_hysteresis()
    print("test_detect_edges_hysteresis PASSED")

    print("\nAll tests passed!")
