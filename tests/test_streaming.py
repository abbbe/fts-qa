"""Tests for streaming analysis components."""

import numpy as np
import tempfile
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from analyze.streaming import (
    StreamingStats,
    StreamingMatcher,
    MatchResult,
    DelayFileWriter,
    DelayFileReader,
)
from edgeio.edges import (
    EdgeFileWriter,
    EdgeFileReader,
    EDGE_RISING,
    EDGE_FALLING,
    write_metadata,
    read_metadata,
)


# =============================================================================
# StreamingStats Tests
# =============================================================================

def test_streaming_stats_basic():
    """Test basic statistics computation."""
    stats = StreamingStats()

    # Add some values
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    for v in values:
        stats.update(v)

    assert stats.count == 5
    assert abs(stats.mean - 3.0) < 1e-10
    assert abs(stats.min - 1.0) < 1e-10
    assert abs(stats.max - 5.0) < 1e-10
    # Population variance of [1,2,3,4,5] = 2.0
    assert abs(stats.variance - 2.0) < 1e-10
    assert abs(stats.std - np.sqrt(2.0)) < 1e-10


def test_streaming_stats_single_value():
    """Test stats with single value."""
    stats = StreamingStats()
    stats.update(42.0)

    assert stats.count == 1
    assert stats.mean == 42.0
    assert stats.min == 42.0
    assert stats.max == 42.0
    assert stats.variance == 0.0
    assert stats.std == 0.0


def test_streaming_stats_empty():
    """Test stats with no values."""
    stats = StreamingStats()

    assert stats.count == 0
    assert stats.mean == 0.0
    assert stats.min == 0.0
    assert stats.max == 0.0
    assert stats.variance == 0.0


def test_streaming_stats_batch_update():
    """Test batch update produces same results as individual updates."""
    values = np.random.randn(1000)

    # Individual updates
    stats1 = StreamingStats()
    for v in values:
        stats1.update(v)

    # Batch update
    stats2 = StreamingStats()
    stats2.update_batch(values)

    assert stats1.count == stats2.count
    assert abs(stats1.mean - stats2.mean) < 1e-10
    assert abs(stats1.std - stats2.std) < 1e-10
    assert stats1.min == stats2.min
    assert stats1.max == stats2.max


def test_streaming_stats_reset():
    """Test reset clears all statistics."""
    stats = StreamingStats()
    stats.update_batch(np.array([1.0, 2.0, 3.0]))

    assert stats.count == 3

    stats.reset()

    assert stats.count == 0
    assert stats.mean == 0.0
    assert len(stats._reservoir) == 0


def test_streaming_stats_percentiles():
    """Test percentile estimation from reservoir."""
    stats = StreamingStats(reservoir_size=1000)

    # Add values 0-999
    for i in range(1000):
        stats.update(float(i))

    # p50 should be around 500
    p50 = stats.percentile(50)
    assert 450 < p50 < 550, f"p50 should be ~500, got {p50}"

    # p95 should be around 950
    p95 = stats.percentile(95)
    assert 900 < p95 < 999, f"p95 should be ~950, got {p95}"


def test_streaming_stats_reservoir_sampling():
    """Test that reservoir sampling works for large datasets."""
    stats = StreamingStats(reservoir_size=100)

    # Add many values (more than reservoir size)
    for i in range(10000):
        stats.update(float(i))

    # Reservoir should be capped at size
    assert len(stats._reservoir) == 100

    # Stats should still be accurate
    assert stats.count == 10000
    assert abs(stats.mean - 4999.5) < 1, f"Mean should be ~4999.5, got {stats.mean}"


def test_streaming_stats_summary():
    """Test summary dictionary generation."""
    stats = StreamingStats()
    stats.update_batch(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))

    summary = stats.summary()

    assert summary['count'] == 5
    assert abs(summary['mean'] - 3.0) < 1e-10
    assert 'std' in summary
    assert 'min' in summary
    assert 'max' in summary
    assert 'p50' in summary
    assert 'p95' in summary
    assert 'p99' in summary


def test_streaming_stats_str():
    """Test string representation."""
    stats = StreamingStats()

    # Empty stats
    assert "No data" in str(stats)

    # With data
    stats.update_batch(np.array([1.0, 2.0, 3.0]))
    s = str(stats)
    assert "n=3" in s
    assert "mean=" in s


# =============================================================================
# StreamingMatcher Tests
# =============================================================================

def test_streaming_matcher_basic():
    """Test basic edge matching."""
    sample_rate = 10e6  # 10 MHz
    matcher = StreamingMatcher(sample_rate=sample_rate)

    # Reference edges at known positions
    ref_times = np.array([1000.0, 2000.0, 3000.0])

    # Target edges slightly delayed (10 samples = 1000 ns at 10 MHz)
    target_times = np.array([1010.0, 2010.0, 3010.0])

    results = list(matcher.match(ref_times, target_times))

    assert len(results) == 3
    assert matcher.match_count == 3
    assert matcher.reject_count == 0

    # All delays should be ~1000 ns
    for r in results:
        assert abs(r.delay_ns - 1000.0) < 1e-6
        assert not r.rejected


def test_streaming_matcher_outlier_rejection():
    """Test that outliers are rejected."""
    sample_rate = 10e6
    max_delay_ns = 5000.0  # 5 us
    matcher = StreamingMatcher(sample_rate=sample_rate, max_delay_ns=max_delay_ns)

    # Reference edges
    ref_times = np.array([1000.0, 2000.0, 3000.0])

    # Target edges: first two normal, third is way off
    target_times = np.array([1010.0, 2010.0, 4000.0])  # Third is 1000 samples = 100,000 ns off

    results = list(matcher.match(ref_times, target_times))

    assert len(results) == 3
    assert matcher.match_count == 2  # First two match
    assert matcher.reject_count == 1  # Third rejected

    # Check rejected flag
    assert not results[0].rejected
    assert not results[1].rejected
    assert results[2].rejected


def test_streaming_matcher_empty_inputs():
    """Test handling of empty inputs."""
    sample_rate = 10e6
    matcher = StreamingMatcher(sample_rate=sample_rate)

    # Empty reference
    results = list(matcher.match(np.array([]), np.array([1000.0])))
    assert len(results) == 0

    # Empty target
    results = list(matcher.match(np.array([1000.0]), np.array([])))
    assert len(results) == 0

    # Both empty
    results = list(matcher.match(np.array([]), np.array([])))
    assert len(results) == 0


def test_streaming_matcher_reset():
    """Test reset clears state."""
    sample_rate = 10e6
    matcher = StreamingMatcher(sample_rate=sample_rate)

    # Do some matching
    ref_times = np.array([1000.0, 2000.0])
    target_times = np.array([1010.0, 2010.0])
    list(matcher.match(ref_times, target_times))

    assert matcher.match_count == 2

    matcher.reset()

    assert matcher.match_count == 0
    assert matcher.reject_count == 0


def test_streaming_matcher_negative_delay():
    """Test matching with negative delays (target before reference)."""
    sample_rate = 10e6
    matcher = StreamingMatcher(sample_rate=sample_rate)

    # Target edges come before reference
    ref_times = np.array([1010.0, 2010.0])
    target_times = np.array([1000.0, 2000.0])

    results = list(matcher.match(ref_times, target_times))

    assert len(results) == 2
    # Delays should be negative (-1000 ns)
    for r in results:
        assert abs(r.delay_ns - (-1000.0)) < 1e-6


def test_streaming_matcher_closest_match():
    """Test that matcher finds closest target for each reference."""
    sample_rate = 10e6
    matcher = StreamingMatcher(sample_rate=sample_rate)

    # Single reference edge
    ref_times = np.array([1000.0])

    # Multiple target edges - matcher should pick closest
    target_times = np.array([900.0, 1005.0, 1100.0])

    results = list(matcher.match(ref_times, target_times))

    assert len(results) == 1
    # Should match with 1005.0 (5 samples = 500 ns delay)
    assert abs(results[0].delay_ns - 500.0) < 1e-6


# =============================================================================
# DelayFileWriter/Reader Tests
# =============================================================================

def test_delay_file_write_read():
    """Test basic write and read of delay records."""
    with tempfile.TemporaryDirectory() as tmpdir:
        delay_file = Path(tmpdir) / "delays.bin"

        # Write some delays
        with DelayFileWriter(delay_file) as writer:
            writer.write(1000.0, 50.0)
            writer.write(2000.0, 51.0)
            writer.write(3000.0, 49.0)

        # Read them back
        reader = DelayFileReader(delay_file)
        data = reader.read_all()

        assert len(data) == 3
        assert abs(data[0]['time'] - 1000.0) < 1e-10
        assert abs(data[0]['delay'] - 50.0) < 1e-10
        assert abs(data[1]['time'] - 2000.0) < 1e-10
        assert abs(data[2]['delay'] - 49.0) < 1e-10


def test_delay_file_batch_write():
    """Test batch writing of delays."""
    with tempfile.TemporaryDirectory() as tmpdir:
        delay_file = Path(tmpdir) / "delays.bin"

        times = np.array([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
        delays = np.array([10.0, 11.0, 12.0, 13.0, 14.0])

        with DelayFileWriter(delay_file) as writer:
            writer.write_batch(times, delays)

        reader = DelayFileReader(delay_file)
        data = reader.read_all()

        assert len(data) == 5
        np.testing.assert_allclose(data['time'], times)
        np.testing.assert_allclose(data['delay'], delays)


def test_delay_file_iter_batches():
    """Test batch iteration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        delay_file = Path(tmpdir) / "delays.bin"

        # Write 100 records
        times = np.arange(100, dtype=np.float64) * 1000
        delays = np.arange(100, dtype=np.float64)

        with DelayFileWriter(delay_file) as writer:
            writer.write_batch(times, delays)

        # Read in batches of 30
        reader = DelayFileReader(delay_file)
        all_data = []
        for batch in reader.iter_batches(batch_size=30):
            all_data.append(batch)

        # Should be 4 batches: 30, 30, 30, 10
        assert len(all_data) == 4
        assert len(all_data[0]) == 30
        assert len(all_data[1]) == 30
        assert len(all_data[2]) == 30
        assert len(all_data[3]) == 10

        # Verify total
        total = np.concatenate(all_data)
        assert len(total) == 100


def test_delay_file_count():
    """Test record counting."""
    with tempfile.TemporaryDirectory() as tmpdir:
        delay_file = Path(tmpdir) / "delays.bin"

        # Write 50 records
        with DelayFileWriter(delay_file) as writer:
            for i in range(50):
                writer.write(float(i * 1000), float(i))

        reader = DelayFileReader(delay_file)
        assert reader.count() == 50


def test_delay_file_nonexistent():
    """Test reading nonexistent file."""
    reader = DelayFileReader(Path("/nonexistent/path/delays.bin"))

    data = reader.read_all()
    assert len(data) == 0

    assert reader.count() == 0

    batches = list(reader.iter_batches())
    assert len(batches) == 0


# =============================================================================
# EdgeFileWriter/Reader Tests
# =============================================================================

def test_edge_file_write_read():
    """Test basic edge file write and read."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Write rising and falling edges
        with EdgeFileWriter(tmpdir, channel=0) as writer:
            rising_times = np.array([1000.0, 2000.0, 3000.0])
            falling_times = np.array([1500.0, 2500.0, 3500.0])
            writer.write_edges(rising_times, EDGE_RISING)
            writer.write_edges(falling_times, EDGE_FALLING)

        # Read them back
        reader = EdgeFileReader(tmpdir, channel=0)
        data = reader.read_all()

        assert len(data) == 6

        # First 3 should be rising
        for i in range(3):
            assert data[i]['type'] == EDGE_RISING
        # Last 3 should be falling
        for i in range(3, 6):
            assert data[i]['type'] == EDGE_FALLING


def test_edge_file_single_write():
    """Test writing single edges."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        with EdgeFileWriter(tmpdir, channel=1) as writer:
            writer.write_edge(1000.5, EDGE_RISING)
            writer.write_edge(1500.5, EDGE_FALLING)
            writer.write_edge(2000.5, EDGE_RISING)

        reader = EdgeFileReader(tmpdir, channel=1)
        data = reader.read_all()

        assert len(data) == 3
        assert abs(data[0]['time'] - 1000.5) < 1e-10
        assert data[0]['type'] == EDGE_RISING
        assert abs(data[1]['time'] - 1500.5) < 1e-10
        assert data[1]['type'] == EDGE_FALLING


def test_edge_file_iter_batches():
    """Test batch iteration of edge files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Write 100 edges
        with EdgeFileWriter(tmpdir, channel=0) as writer:
            times = np.arange(100, dtype=np.float64) * 5000
            writer.write_edges(times, EDGE_RISING)

        # Read in batches
        reader = EdgeFileReader(tmpdir, channel=0)
        batches = list(reader.iter_batches(batch_size=30))

        assert len(batches) == 4  # 30, 30, 30, 10

        total = np.concatenate(batches)
        assert len(total) == 100


def test_edge_file_read_range():
    """Test reading a range of edges."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Write 100 edges
        with EdgeFileWriter(tmpdir, channel=0) as writer:
            times = np.arange(100, dtype=np.float64) * 1000
            writer.write_edges(times, EDGE_RISING)

        reader = EdgeFileReader(tmpdir, channel=0)

        # Read edges 20-30
        data = reader.read_range(20, 30)

        assert len(data) == 10
        assert abs(data[0]['time'] - 20000.0) < 1e-10
        assert abs(data[9]['time'] - 29000.0) < 1e-10


def test_edge_file_edge_count():
    """Test edge counting."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        with EdgeFileWriter(tmpdir, channel=0) as writer:
            times = np.arange(75, dtype=np.float64)
            writer.write_edges(times, EDGE_RISING)

        reader = EdgeFileReader(tmpdir, channel=0)
        assert reader.edge_count() == 75


def test_edge_file_multiple_channels():
    """Test writing to multiple channels."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Write to channel 0
        with EdgeFileWriter(tmpdir, channel=0) as writer:
            writer.write_edges(np.array([1000.0, 2000.0]), EDGE_RISING)

        # Write to channel 1
        with EdgeFileWriter(tmpdir, channel=1) as writer:
            writer.write_edges(np.array([1010.0, 2010.0, 3010.0]), EDGE_RISING)

        # Read separately
        reader0 = EdgeFileReader(tmpdir, channel=0)
        reader1 = EdgeFileReader(tmpdir, channel=1)

        assert reader0.edge_count() == 2
        assert reader1.edge_count() == 3


# =============================================================================
# Metadata Tests
# =============================================================================

def test_metadata_write_read():
    """Test metadata file I/O."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Write metadata
        write_metadata(
            tmpdir,
            sample_rate=10e6,
            threshold=0.4,
            channel_count=2,
            pulse_freq=2000.0,
            custom_field="test",
        )

        # Read it back
        meta = read_metadata(tmpdir)

        assert meta['sample_rate'] == 10e6
        assert meta['threshold'] == 0.4
        assert meta['channel_count'] == 2
        assert meta['pulse_freq'] == 2000.0
        assert meta['custom_field'] == "test"
        assert meta['version'] == 1
        assert 'start_time' in meta


# =============================================================================
# Integration Tests
# =============================================================================

def test_full_streaming_pipeline():
    """Test complete streaming pipeline: match edges -> compute stats -> write delays."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        sample_rate = 10e6

        # Simulate edge detection results
        n_edges = 1000
        ref_times = np.arange(n_edges, dtype=np.float64) * 5000  # Every 5000 samples

        # Target times with small random delays (mean 100 ns = 1 sample)
        np.random.seed(42)
        target_delays_ns = np.random.normal(100.0, 20.0, n_edges)  # 100 +/- 20 ns
        target_delays_samples = target_delays_ns / (1e9 / sample_rate)
        target_times = ref_times + target_delays_samples

        # Match
        matcher = StreamingMatcher(sample_rate=sample_rate, max_delay_ns=50000)
        stats = StreamingStats()

        delay_file = tmpdir / "delays.bin"
        with DelayFileWriter(delay_file) as writer:
            for result in matcher.match(ref_times, target_times):
                if not result.rejected:
                    stats.update(result.delay_ns)
                    writer.write(result.time_samples, result.delay_ns)

        # Verify stats
        assert stats.count == n_edges
        assert abs(stats.mean - 100.0) < 5.0, f"Mean should be ~100 ns, got {stats.mean}"
        assert abs(stats.std - 20.0) < 5.0, f"Std should be ~20 ns, got {stats.std}"

        # Verify delays file
        reader = DelayFileReader(delay_file)
        assert reader.count() == n_edges

        data = reader.read_all()
        np.testing.assert_allclose(data['time'], ref_times)
        np.testing.assert_allclose(data['delay'], target_delays_ns, rtol=1e-6)


if __name__ == "__main__":
    # StreamingStats tests
    test_streaming_stats_basic()
    print("test_streaming_stats_basic PASSED")

    test_streaming_stats_single_value()
    print("test_streaming_stats_single_value PASSED")

    test_streaming_stats_empty()
    print("test_streaming_stats_empty PASSED")

    test_streaming_stats_batch_update()
    print("test_streaming_stats_batch_update PASSED")

    test_streaming_stats_reset()
    print("test_streaming_stats_reset PASSED")

    test_streaming_stats_percentiles()
    print("test_streaming_stats_percentiles PASSED")

    test_streaming_stats_reservoir_sampling()
    print("test_streaming_stats_reservoir_sampling PASSED")

    test_streaming_stats_summary()
    print("test_streaming_stats_summary PASSED")

    test_streaming_stats_str()
    print("test_streaming_stats_str PASSED")

    # StreamingMatcher tests
    test_streaming_matcher_basic()
    print("test_streaming_matcher_basic PASSED")

    test_streaming_matcher_outlier_rejection()
    print("test_streaming_matcher_outlier_rejection PASSED")

    test_streaming_matcher_empty_inputs()
    print("test_streaming_matcher_empty_inputs PASSED")

    test_streaming_matcher_reset()
    print("test_streaming_matcher_reset PASSED")

    test_streaming_matcher_negative_delay()
    print("test_streaming_matcher_negative_delay PASSED")

    test_streaming_matcher_closest_match()
    print("test_streaming_matcher_closest_match PASSED")

    # DelayFile tests
    test_delay_file_write_read()
    print("test_delay_file_write_read PASSED")

    test_delay_file_batch_write()
    print("test_delay_file_batch_write PASSED")

    test_delay_file_iter_batches()
    print("test_delay_file_iter_batches PASSED")

    test_delay_file_count()
    print("test_delay_file_count PASSED")

    test_delay_file_nonexistent()
    print("test_delay_file_nonexistent PASSED")

    # EdgeFile tests
    test_edge_file_write_read()
    print("test_edge_file_write_read PASSED")

    test_edge_file_single_write()
    print("test_edge_file_single_write PASSED")

    test_edge_file_iter_batches()
    print("test_edge_file_iter_batches PASSED")

    test_edge_file_read_range()
    print("test_edge_file_read_range PASSED")

    test_edge_file_edge_count()
    print("test_edge_file_edge_count PASSED")

    test_edge_file_multiple_channels()
    print("test_edge_file_multiple_channels PASSED")

    # Metadata tests
    test_metadata_write_read()
    print("test_metadata_write_read PASSED")

    # Integration tests
    test_full_streaming_pipeline()
    print("test_full_streaming_pipeline PASSED")

    print("\n" + "="*60)
    print("All streaming tests passed!")
    print("="*60)
