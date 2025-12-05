"""Tests for edge detection module."""

import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from detect.edges import detect_edges, detect_peaks, detect_crossings, StreamingPeakDetector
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


def test_detect_peaks_basic():
    """Test peak-based edge detection on synthetic signal."""
    n = 10000
    signal = np.zeros(n, dtype=np.float64)

    # Add pulses at known positions - create triangular spikes that have clear peaks
    pulse_positions = [1000, 3000, 5000, 7000, 9000]

    for pos in pulse_positions:
        if pos + 100 < n:
            # Rising edge: triangular negative spike (trough) centered at pos+2
            signal[pos] = -0.3
            signal[pos+1] = -0.5
            signal[pos+2] = -0.7  # Peak of trough
            signal[pos+3] = -0.5
            signal[pos+4] = -0.3
            # Return to zero
            signal[pos+5:pos+50] = 0.0
            # Falling edge: triangular positive spike (peak) centered at pos+52
            signal[pos+50] = 0.3
            signal[pos+51] = 0.5
            signal[pos+52] = 0.7  # Peak
            signal[pos+53] = 0.5
            signal[pos+54] = 0.3
            signal[pos+55:pos+100] = 0.0

    rising, falling = detect_peaks(signal, min_height=0.5, min_distance=100)

    assert len(rising) == 5, f"Expected 5 rising edges, got {len(rising)}"
    assert len(falling) == 5, f"Expected 5 falling edges, got {len(falling)}"

    # Check positions are approximately correct (peaks should be at pos+2 and pos+52)
    for i, pos in enumerate(pulse_positions):
        assert abs(rising[i] - (pos + 2)) < 1, f"Rising edge {i} at wrong position: {rising[i]}, expected ~{pos+2}"
        assert abs(falling[i] - (pos + 52)) < 1, f"Falling edge {i} at wrong position: {falling[i]}, expected ~{pos+52}"


def test_detect_peaks_subsample_precision():
    """Test that peak detection provides sub-sample accuracy."""
    n = 1000
    signal = np.zeros(n, dtype=np.float64)

    # Create a peak with known fractional position using a parabola
    # Peak should be at 500.3
    true_peak = 500.3
    for i in range(495, 506):
        signal[i] = 0.8 - 0.1 * (i - true_peak) ** 2

    rising, falling = detect_peaks(signal, min_height=0.5, min_distance=100)

    assert len(falling) == 1, f"Expected 1 falling edge (peak), got {len(falling)}"
    # Sub-sample precision should be within 0.1 samples
    assert abs(falling[0] - true_peak) < 0.1, f"Peak should be at ~{true_peak}, got {falling[0]}"


def test_detect_peaks_no_false_triggers():
    """Test that noise below threshold doesn't trigger peaks."""
    n = 10000
    np.random.seed(42)
    signal = np.random.randn(n) * 0.1  # Noise with stddev 0.1

    rising, falling = detect_peaks(signal, min_height=0.5, min_distance=100)

    assert len(rising) == 0, f"Should have no rising edges in noise, got {len(rising)}"
    assert len(falling) == 0, f"Should have no falling edges in noise, got {len(falling)}"


def test_detect_peaks_min_distance():
    """Test that min_distance prevents detecting peaks too close together."""
    n = 1000
    signal = np.zeros(n, dtype=np.float64)

    # Two triangular peaks close together (30 samples apart)
    # First peak at 102
    signal[100] = 0.4
    signal[101] = 0.6
    signal[102] = 0.8
    signal[103] = 0.6
    signal[104] = 0.4
    # Second peak at 132
    signal[130] = 0.4
    signal[131] = 0.6
    signal[132] = 0.8
    signal[133] = 0.6
    signal[134] = 0.4

    # With min_distance=50, should only detect one peak
    rising, falling = detect_peaks(signal, min_height=0.5, min_distance=50)
    assert len(falling) == 1, f"Expected 1 peak with min_distance=50, got {len(falling)}"

    # With min_distance=20, should detect both peaks
    rising, falling = detect_peaks(signal, min_height=0.5, min_distance=20)
    assert len(falling) == 2, f"Expected 2 peaks with min_distance=20, got {len(falling)}"


def test_streaming_detector_basic():
    """Test streaming detector produces same results as batch."""
    np.random.seed(42)

    # Create signal with known pulses - triangular spikes
    n = 10000
    signal_a = np.zeros(n, dtype=np.float64)
    signal_b = np.zeros(n, dtype=np.float64)

    pulse_positions = [500, 1500, 2500, 3500, 4500, 5500, 6500, 7500, 8500, 9500]
    for pos in pulse_positions:
        if pos + 60 < n:
            # Channel A: triangular spikes
            signal_a[pos] = -0.3
            signal_a[pos+1] = -0.5
            signal_a[pos+2] = -0.7
            signal_a[pos+3] = -0.5
            signal_a[pos+4] = -0.3
            signal_a[pos+50] = 0.3
            signal_a[pos+51] = 0.5
            signal_a[pos+52] = 0.7
            signal_a[pos+53] = 0.5
            signal_a[pos+54] = 0.3
            # Channel B: slightly delayed triangular spikes
            signal_b[pos+2] = -0.3
            signal_b[pos+3] = -0.5
            signal_b[pos+4] = -0.7
            signal_b[pos+5] = -0.5
            signal_b[pos+6] = -0.3
            signal_b[pos+52] = 0.3
            signal_b[pos+53] = 0.5
            signal_b[pos+54] = 0.7
            signal_b[pos+55] = 0.5
            signal_b[pos+56] = 0.3

    # Batch detection
    rising_a_batch, falling_a_batch = detect_peaks(signal_a, min_height=0.5, min_distance=100)
    rising_b_batch, falling_b_batch = detect_peaks(signal_b, min_height=0.5, min_distance=100)

    # Streaming detection (process in chunks)
    detector = StreamingPeakDetector(min_height=0.5, min_distance=100)
    chunk_size = 1000
    all_rising_a = []
    all_falling_a = []
    all_rising_b = []
    all_falling_b = []

    for i in range(0, n, chunk_size):
        chunk_a = signal_a[i:i+chunk_size]
        chunk_b = signal_b[i:i+chunk_size]
        edges = detector.process(chunk_a, chunk_b)
        if len(edges['rising_a']) > 0:
            all_rising_a.append(edges['rising_a'])
        if len(edges['falling_a']) > 0:
            all_falling_a.append(edges['falling_a'])
        if len(edges['rising_b']) > 0:
            all_rising_b.append(edges['rising_b'])
        if len(edges['falling_b']) > 0:
            all_falling_b.append(edges['falling_b'])

    rising_a_stream = np.concatenate(all_rising_a) if all_rising_a else np.array([])
    falling_a_stream = np.concatenate(all_falling_a) if all_falling_a else np.array([])
    rising_b_stream = np.concatenate(all_rising_b) if all_rising_b else np.array([])
    falling_b_stream = np.concatenate(all_falling_b) if all_falling_b else np.array([])

    # Should have same number of edges
    assert len(rising_a_stream) == len(rising_a_batch), \
        f"Streaming rising_a count {len(rising_a_stream)} != batch {len(rising_a_batch)}"
    assert len(falling_a_stream) == len(falling_a_batch), \
        f"Streaming falling_a count {len(falling_a_stream)} != batch {len(falling_a_batch)}"

    # Edge times should match closely
    if len(rising_a_batch) > 0:
        np.testing.assert_allclose(rising_a_stream, rising_a_batch, atol=0.5,
            err_msg="Streaming rising_a times don't match batch")
    if len(falling_a_batch) > 0:
        np.testing.assert_allclose(falling_a_stream, falling_a_batch, atol=0.5,
            err_msg="Streaming falling_a times don't match batch")


def test_streaming_detector_boundary():
    """Test that streaming detector correctly handles edges at chunk boundaries."""
    n = 200
    signal = np.zeros(n, dtype=np.float64)

    # Put a peak right at the boundary between two chunks (at position 99-101)
    # When processing in chunks of 100, this peak spans the boundary
    signal[98:103] = [0.3, 0.6, 0.8, 0.6, 0.3]

    # Batch detection
    _, falling_batch = detect_peaks(signal, min_height=0.5, min_distance=50)
    assert len(falling_batch) == 1, f"Batch should find 1 peak, got {len(falling_batch)}"

    # Streaming detection with chunk size that splits the peak
    detector = StreamingPeakDetector(min_height=0.5, min_distance=50)
    edges1 = detector.process(signal[:100], np.zeros(100))
    edges2 = detector.process(signal[100:], np.zeros(100))

    all_falling = []
    if len(edges1['falling_a']) > 0:
        all_falling.append(edges1['falling_a'])
    if len(edges2['falling_a']) > 0:
        all_falling.append(edges2['falling_a'])

    falling_stream = np.concatenate(all_falling) if all_falling else np.array([])

    # Should find exactly 1 peak, same as batch
    assert len(falling_stream) == 1, f"Streaming should find 1 peak, got {len(falling_stream)}"

    # Peak position should match
    np.testing.assert_allclose(falling_stream[0], falling_batch[0], atol=0.5,
        err_msg=f"Streaming peak at {falling_stream[0]} != batch peak at {falling_batch[0]}")


def test_detect_crossings_basic():
    """Test threshold crossing detection on synthetic signal."""
    n = 10000
    signal = np.zeros(n, dtype=np.float64)

    # Create AC-coupled-style pulses with linear rising edge
    pulse_positions = [1000, 3000, 5000, 7000, 9000]

    for pos in pulse_positions:
        if pos + 100 < n:
            # Rising edge: linear ramp down to -0.7 (negative spike)
            signal[pos:pos+5] = [-0.2, -0.4, -0.5, -0.6, -0.7]
            signal[pos+5:pos+50] = 0.0
            # Falling edge: linear ramp up to +0.7 (positive spike)
            signal[pos+50:pos+55] = [0.2, 0.4, 0.5, 0.6, 0.7]
            signal[pos+55:pos+100] = 0.0

    rising, falling = detect_crossings(signal, threshold=0.4, min_distance=100)

    assert len(rising) == 5, f"Expected 5 rising edges, got {len(rising)}"
    assert len(falling) == 5, f"Expected 5 falling edges, got {len(falling)}"


def test_detect_crossings_subsample():
    """Test that threshold crossing gives sub-sample precision."""
    n = 1000
    signal = np.zeros(n, dtype=np.float64)

    # Create a linear ramp that crosses 0.4 at a fractional sample
    # Values: 0.3 at 500, 0.5 at 501 -> crossing at 500.5
    signal[500] = 0.3
    signal[501] = 0.5

    _, falling = detect_crossings(signal, threshold=0.4, min_distance=100)

    assert len(falling) == 1, f"Expected 1 crossing, got {len(falling)}"
    # Linear interpolation: (0.4 - 0.3) / (0.5 - 0.3) = 0.5
    # So crossing should be at 500 + 0.5 = 500.5
    assert abs(falling[0] - 500.5) < 0.01, f"Expected crossing at 500.5, got {falling[0]}"


if __name__ == "__main__":
    # Legacy tests
    test_detect_edges_basic()
    print("test_detect_edges_basic PASSED")

    test_parabolic_refine()
    print("test_parabolic_refine PASSED")

    test_detect_edges_no_false_triggers()
    print("test_detect_edges_no_false_triggers PASSED")

    test_detect_edges_hysteresis()
    print("test_detect_edges_hysteresis PASSED")

    # New peak-based tests
    test_detect_peaks_basic()
    print("test_detect_peaks_basic PASSED")

    test_detect_peaks_subsample_precision()
    print("test_detect_peaks_subsample_precision PASSED")

    test_detect_peaks_no_false_triggers()
    print("test_detect_peaks_no_false_triggers PASSED")

    test_detect_peaks_min_distance()
    print("test_detect_peaks_min_distance PASSED")

    test_streaming_detector_basic()
    print("test_streaming_detector_basic PASSED")

    test_streaming_detector_boundary()
    print("test_streaming_detector_boundary PASSED")

    # Threshold crossing tests
    test_detect_crossings_basic()
    print("test_detect_crossings_basic PASSED")

    test_detect_crossings_subsample()
    print("test_detect_crossings_subsample PASSED")

    print("\nAll tests passed!")
