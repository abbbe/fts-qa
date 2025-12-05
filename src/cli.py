#!/usr/bin/env python3
"""
FTS-QA Command Line Interface

Commands:
    analyze  - Analyze captured data file
    capture  - Capture data from USRP RX
    stream   - Continuous capture with live feedback
    generate - Generate test signals on USRP TX
"""

import warnings
warnings.filterwarnings("ignore", message="A NumPy version")

import argparse
import sys
import numpy as np
from pathlib import Path


def cmd_analyze(args):
    """Analyze a captured .cfile"""
    from detect import detect_crossings
    from analyze import match_edges, generate_report
    from analyze.stats import compute_periods, compute_period_stats, compute_frequency_skew
    from analyze.report import plot_periods, plot_period_histogram, generate_html_report

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}")
        return 1

    print(f"Loading {input_path}...")
    data = np.fromfile(input_path, dtype=np.complex64)

    # Skip initial samples
    skip_samples = int(args.skip * args.sample_rate)
    if skip_samples > 0:
        if skip_samples >= len(data):
            print(f"Error: Skip ({args.skip}s) exceeds file duration")
            return 1
        data = data[skip_samples:]
        print(f"Skipped first {args.skip}s ({skip_samples:,} samples)")

    # Extract channels from complex I/Q
    chan_a = data.real
    chan_b = data.imag

    print(f"Loaded {len(chan_a):,} samples ({len(chan_a)/args.sample_rate:.2f} seconds)")

    # Print signal stats
    print(f"\nSignal statistics:")
    print(f"  Channel A: min={chan_a.min():.3f}, max={chan_a.max():.3f}, mean={chan_a.mean():.3f}, std={chan_a.std():.3f}")
    print(f"  Channel B: min={chan_b.min():.3f}, max={chan_b.max():.3f}, mean={chan_b.mean():.3f}, std={chan_b.std():.3f}")

    # Compute min_distance from pulse frequency
    # At 2kHz pulses and 10MSps, period = 5000 samples, so min_distance ~2500 would be safe
    # Use half period as minimum distance between same-type edges
    samples_per_period = args.sample_rate / args.pulse_freq
    min_distance = int(samples_per_period * 0.4)  # 40% of period

    # Detect edges using threshold crossing with linear interpolation
    # More robust than peak detection for asymmetric AC-coupled signals
    print(f"Detecting edges (threshold crossing, threshold={args.threshold}, min_distance={min_distance})...")
    rising_a, falling_a = detect_crossings(chan_a, threshold=args.threshold, min_distance=min_distance)
    rising_b, falling_b = detect_crossings(chan_b, threshold=args.threshold, min_distance=min_distance)

    print(f"  Channel A: {len(rising_a)} rising, {len(falling_a)} falling")
    print(f"  Channel B: {len(rising_b)} rising, {len(falling_b)} falling")

    # Select which edge type to analyze
    if args.edge_type == 'rising':
        times_a, times_b = rising_a, rising_b
    elif args.edge_type == 'falling':
        times_a, times_b = falling_a, falling_b
    else:  # both - use falling (positive threshold crossing is cleaner)
        times_a, times_b = falling_a, falling_b

    if len(times_a) == 0 or len(times_b) == 0:
        print("Error: No edges detected. Try lowering --threshold.")
        return 1

    # Match edges and compute delays
    print("Matching edges...")
    matched_a, matched_b, delays = match_edges(times_a, times_b, args.sample_rate)
    print(f"  Matched {len(delays)} edge pairs")

    # Compute period/frequency analysis
    print("\nPeriod analysis...")
    periods_a = compute_periods(times_a, args.sample_rate)
    periods_b = compute_periods(times_b, args.sample_rate)

    stats_a = compute_period_stats(periods_a, args.pulse_freq)
    stats_b = compute_period_stats(periods_b, args.pulse_freq)
    skew_ppm, skew_ns_per_sec = compute_frequency_skew(periods_a, periods_b)

    print(f"  Channel A: {stats_a}")
    print(f"  Channel B: {stats_b}")
    print(f"  Frequency skew: {skew_ppm:+.3f} ppm ({skew_ns_per_sec:+.1f} ns/s drift)")

    # Generate report
    output_dir = Path(args.output) if args.output else input_path.parent / f"{input_path.stem}_results"

    metadata = {
        'input_file': str(input_path),
        'edge_type': args.edge_type,
        'threshold': args.threshold,
        'min_distance': min_distance,
        'detection_method': 'threshold-crossing',
        'period_stats_a': {
            'mean_us': stats_a.mean_us,
            'std_us': stats_a.std_us,
            'freq_hz': stats_a.freq_hz,
            'freq_ppm_error': stats_a.freq_ppm_error,
        },
        'period_stats_b': {
            'mean_us': stats_b.mean_us,
            'std_us': stats_b.std_us,
            'freq_hz': stats_b.freq_hz,
            'freq_ppm_error': stats_b.freq_ppm_error,
        },
        'frequency_skew_ppm': skew_ppm,
        'frequency_skew_ns_per_sec': skew_ns_per_sec,
    }

    print(f"\nGenerating report in {output_dir}...")
    stats = generate_report(
        delays,
        output_dir,
        args.sample_rate,
        times_a,
        args.pulse_freq,
        metadata,
    )

    # Generate period plots
    plot_periods(periods_a, periods_b, args.sample_rate, times_a, times_b,
                 output_dir / "periods.png", args.pulse_freq)
    plot_period_histogram(periods_a, periods_b, output_dir / "period_histogram.png",
                          args.pulse_freq)

    # Generate HTML report
    html_path = generate_html_report(
        output_dir,
        stats,
        period_stats_a=metadata['period_stats_a'],
        period_stats_b=metadata['period_stats_b'],
        frequency_skew_ppm=skew_ppm,
        frequency_skew_ns_per_sec=skew_ns_per_sec,
        metadata=metadata,
    )

    print(f"\nDone. Results saved to {output_dir}/")
    print(f"Open {html_path} in browser for full report")
    return 0


def cmd_capture(args):
    """Capture data from USRP RX (192.168.10.2 with GPSDO)"""
    from capture.usrp import USRPCapture

    print(f"Capturing {args.samples:,.0f} samples to {args.output}...")

    capture = USRPCapture(
        sample_rate=args.sample_rate,
        freq=args.freq,
        gain=args.gain,
    )

    capture.capture(int(args.samples), args.output)
    print("Done.")
    return 0


def cmd_stream(args):
    """Continuous capture with live jitter analysis"""
    from capture.usrp import USRPCapture
    from detect import StreamingPeakDetector
    from analyze import match_edges
    from analyze.stats import compute_stats
    import time

    print(f"Streaming capture with live jitter analysis...")
    print(f"  Duration: {args.duration}s")
    print(f"  Sample rate: {args.sample_rate/1e6:.1f} MSps")
    print(f"  Pulse freq: {args.pulse_freq} Hz")
    print(f"  Min height: {args.min_height}")

    # Compute min_distance from pulse frequency
    samples_per_period = args.sample_rate / args.pulse_freq
    min_distance = int(samples_per_period * 0.4)

    # Initialize detector
    detector = StreamingPeakDetector(
        min_height=args.min_height,
        min_distance=min_distance,
    )

    # Accumulators for edges
    all_rising_a = []
    all_rising_b = []
    all_falling_a = []
    all_falling_b = []

    chunk_count = 0
    start_time = time.time()
    last_report_time = start_time

    def process_chunk(data):
        nonlocal chunk_count, last_report_time

        chan_a = data.real.astype(np.float64)
        chan_b = data.imag.astype(np.float64)

        # Detect edges in this chunk
        edges = detector.process(chan_a, chan_b)

        # Accumulate
        if len(edges['rising_a']) > 0:
            all_rising_a.append(edges['rising_a'])
        if len(edges['rising_b']) > 0:
            all_rising_b.append(edges['rising_b'])
        if len(edges['falling_a']) > 0:
            all_falling_a.append(edges['falling_a'])
        if len(edges['falling_b']) > 0:
            all_falling_b.append(edges['falling_b'])

        chunk_count += 1

        # Report every second
        now = time.time()
        if now - last_report_time >= 1.0:
            elapsed = now - start_time
            samples = detector.samples_processed
            n_rising_a = sum(len(x) for x in all_rising_a)
            n_rising_b = sum(len(x) for x in all_rising_b)

            # Compute jitter stats if we have enough edges
            if n_rising_a > 10 and n_rising_b > 10:
                times_a = np.concatenate(all_rising_a) if all_rising_a else np.array([])
                times_b = np.concatenate(all_rising_b) if all_rising_b else np.array([])
                _, _, delays = match_edges(times_a, times_b, args.sample_rate)

                if len(delays) > 0:
                    stats = compute_stats(delays, args.pulse_freq)
                    print(f"[{elapsed:5.1f}s] {samples/1e6:.1f}M samples, "
                          f"{len(delays)} edges, "
                          f"mean={stats.mean_ns:+.1f}ns, "
                          f"std={stats.std_ns:.1f}ns, "
                          f"max={stats.max_ns:.1f}ns")
                else:
                    print(f"[{elapsed:5.1f}s] {samples/1e6:.1f}M samples, "
                          f"edges: A={n_rising_a}, B={n_rising_b} (no matches yet)")
            else:
                print(f"[{elapsed:5.1f}s] {samples/1e6:.1f}M samples, "
                      f"edges: A={n_rising_a}, B={n_rising_b}")

            last_report_time = now

        return True  # Continue streaming

    # Start capture
    capture = USRPCapture(
        sample_rate=args.sample_rate,
        freq=args.freq,
        gain=args.gain,
    )

    try:
        capture.stream(
            callback=process_chunk,
            chunk_samples=int(args.sample_rate * 0.1),  # 100ms chunks
            duration=args.duration,
        )
    except KeyboardInterrupt:
        print("\nStopped by user.")

    # Final stats
    print("\n--- Final Statistics ---")
    times_a = np.concatenate(all_rising_a) if all_rising_a else np.array([])
    times_b = np.concatenate(all_rising_b) if all_rising_b else np.array([])

    if len(times_a) > 0 and len(times_b) > 0:
        _, _, delays = match_edges(times_a, times_b, args.sample_rate)
        if len(delays) > 0:
            stats = compute_stats(delays, args.pulse_freq)
            print(f"Total samples: {detector.samples_processed:,}")
            print(f"Total edge pairs: {len(delays)}")
            print(stats)
    else:
        print("No edges detected.")

    return 0


def cmd_generate(args):
    """Generate test signals on USRP TX (192.168.10.3)"""
    from capture.usrp import USRPTransmit
    from generate.waveforms import generate_square_pulses

    duration_str = f"{args.duration} s" if args.duration else "indefinite (Ctrl+C to stop)"
    print(f"Generating 50% duty cycle square wave:")
    print(f"  Pulse freq:  {args.pulse_freq/1e3:.1f} kHz")
    print(f"  Phase shift: {args.phase} ns")
    print(f"  Jitter std:  {args.jitter} ns")
    print(f"  Amplitude:   {args.amplitude}")
    print(f"  Duration:    {duration_str}")
    print(f"  MIMO clock:  {not args.no_mimo}")

    # Generate waveform (1 second buffer, will repeat)
    waveform_duration = min(args.duration, 1.0) if args.duration else 1.0
    waveform = generate_square_pulses(
        freq=args.pulse_freq,
        sample_rate=args.sample_rate,
        phase_shift_ns=args.phase,
        jitter_std_ns=args.jitter,
        duration=waveform_duration,
        amplitude=args.amplitude,
    )

    # Transmit
    tx = USRPTransmit(
        sample_rate=args.sample_rate,
        use_mimo_clock=not args.no_mimo,
    )
    tx.transmit_waveform(waveform, duration=args.duration, repeat=True)

    print("Done.")
    return 0


def cmd_capture_edges(args):
    """Capture from USRP and detect edges, writing to per-channel binary files."""
    from capture.usrp import USRPCapture
    from detect import StreamingCrossingDetector
    from edgeio import EdgeFileWriter, write_metadata, EDGE_RISING, EDGE_FALLING
    import time

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compute min_distance from pulse frequency
    samples_per_period = args.sample_rate / args.pulse_freq
    min_distance = int(samples_per_period * 0.4)
    skip_samples = int(args.skip * args.sample_rate)

    print(f"Capturing edges to {output_dir}/")
    print(f"  Duration: {args.duration}s")
    print(f"  Sample rate: {args.sample_rate/1e6:.1f} MSps")
    print(f"  Pulse freq: {args.pulse_freq} Hz")
    print(f"  Threshold: {args.threshold}")
    print(f"  Skip: {args.skip}s ({skip_samples} samples)")
    print(f"  Min distance: {min_distance} samples")

    # Write metadata
    write_metadata(
        output_dir,
        sample_rate=args.sample_rate,
        threshold=args.threshold,
        channel_count=2,
        pulse_freq=args.pulse_freq,
        skip_samples=skip_samples,
        min_distance=min_distance,
    )

    # Initialize detectors (one per channel)
    detector_a = StreamingCrossingDetector(
        threshold=args.threshold,
        min_distance=min_distance,
        skip_samples=skip_samples,
    )
    detector_b = StreamingCrossingDetector(
        threshold=args.threshold,
        min_distance=min_distance,
        skip_samples=skip_samples,
    )

    # Open edge files
    writer_a = EdgeFileWriter(output_dir, channel=0)
    writer_b = EdgeFileWriter(output_dir, channel=1)

    start_time = time.time()
    last_report_time = start_time

    def process_chunk(data):
        nonlocal last_report_time

        chan_a = data.real.astype(np.float64)
        chan_b = data.imag.astype(np.float64)

        # Detect edges
        edges_a = detector_a.process(chan_a)
        edges_b = detector_b.process(chan_b)

        # Write edges
        writer_a.write_edges(edges_a['rising'], EDGE_RISING)
        writer_a.write_edges(edges_a['falling'], EDGE_FALLING)
        writer_b.write_edges(edges_b['rising'], EDGE_RISING)
        writer_b.write_edges(edges_b['falling'], EDGE_FALLING)

        # Periodic report
        now = time.time()
        if now - last_report_time >= 1.0:
            elapsed = now - start_time
            samples = detector_a.samples_processed
            print(f"[{elapsed:5.1f}s] {samples/1e6:.1f}M samples, "
                  f"edges: A={writer_a.edge_count}, B={writer_b.edge_count}")
            writer_a.flush()
            writer_b.flush()
            last_report_time = now

        return True  # Continue streaming

    # Start capture
    capture = USRPCapture(
        sample_rate=args.sample_rate,
        freq=args.freq,
        gain=args.gain,
    )

    try:
        capture.stream(
            callback=process_chunk,
            chunk_samples=int(args.sample_rate * 0.1),  # 100ms chunks
            duration=args.duration,
        )
    except KeyboardInterrupt:
        print("\nStopped by user.")

    writer_a.close()
    writer_b.close()

    print(f"\nCapture complete:")
    print(f"  Total samples: {detector_a.samples_processed:,}")
    print(f"  Channel A edges: {writer_a.edge_count}")
    print(f"  Channel B edges: {writer_b.edge_count}")
    print(f"  Output: {output_dir}/")

    return 0


def analyze_cfile_streaming(args):
    """Memory-bounded streaming analysis of raw .cfile"""
    from detect import StreamingCrossingDetector
    from analyze.streaming import StreamingMatcher, StreamingStats, DelayFileWriter
    from analyze.report import (
        plot_histogram, plot_timeseries, generate_html_report,
        plot_periods, plot_period_histogram,
    )
    from analyze.stats import JitterStats, compute_periods, compute_period_stats, compute_frequency_skew

    input_path = Path(args.input)
    sample_rate = args.sample_rate
    pulse_freq = args.pulse_freq

    # Compute parameters
    samples_per_period = sample_rate / pulse_freq
    min_distance = int(samples_per_period * 0.4)
    skip_samples = int(args.skip * sample_rate)
    period_ns = 1e9 / pulse_freq
    max_delay_ns = period_ns * 0.1

    # Get file size to show progress
    file_size = input_path.stat().st_size
    total_samples = file_size // 8  # complex64 = 8 bytes
    duration_s = total_samples / sample_rate

    print(f"Streaming analysis of {input_path}")
    print(f"  File size: {file_size / 1e9:.2f} GB ({total_samples:,} samples, {duration_s:.1f}s)")
    print(f"  Sample rate: {sample_rate/1e6:.1f} MSps")
    print(f"  Pulse freq: {pulse_freq} Hz")
    print(f"  Threshold: {args.threshold}")
    print(f"  Skip: {args.skip}s ({skip_samples:,} samples)")
    print(f"  Max delay: {max_delay_ns:.0f}ns")

    # Initialize detectors (one per channel)
    detector_a = StreamingCrossingDetector(
        threshold=args.threshold,
        min_distance=min_distance,
        skip_samples=skip_samples,
    )
    detector_b = StreamingCrossingDetector(
        threshold=args.threshold,
        min_distance=min_distance,
        skip_samples=skip_samples,
    )

    # Initialize matcher and stats
    matcher = StreamingMatcher(sample_rate=sample_rate, max_delay_ns=max_delay_ns)
    stats = StreamingStats()

    # Accumulators for delays and edge times (for plotting)
    all_times = []
    all_delays = []
    all_edge_times_a = []
    all_edge_times_b = []

    CHUNK_SIZE = 1_000_000  # 1M samples per chunk (8MB)
    samples_processed = 0
    last_report_samples = 0

    print(f"\nProcessing...")

    with open(input_path, 'rb') as f:
        while True:
            # Read chunk of complex64 data
            chunk = np.fromfile(f, dtype=np.complex64, count=CHUNK_SIZE)
            if len(chunk) == 0:
                break

            # Detect edges in each channel
            edges_a = detector_a.process(chunk.real.astype(np.float64))
            edges_b = detector_b.process(chunk.imag.astype(np.float64))

            # Use falling edges (more reliable for AC-coupled signals)
            ref_times = edges_a['falling']
            target_times = edges_b['falling']

            # Accumulate edge times for period analysis
            if len(ref_times) > 0:
                all_edge_times_a.extend(ref_times)
            if len(target_times) > 0:
                all_edge_times_b.extend(target_times)

            # Match edges and update stats
            for result in matcher.match(ref_times, target_times):
                if not result.rejected:
                    all_times.append(result.time_samples)
                    all_delays.append(result.delay_ns)
                    stats.update(result.delay_ns)

            samples_processed += len(chunk)

            # Progress report every 10M samples
            if samples_processed - last_report_samples >= 10_000_000:
                pct = 100 * samples_processed / total_samples
                print(f"  [{pct:5.1f}%] {samples_processed/1e6:.0f}M samples, "
                      f"{stats.count} matches, {matcher.reject_count} rejected")
                last_report_samples = samples_processed

    all_times = np.array(all_times)
    all_delays = np.array(all_delays)
    all_edge_times_a = np.array(all_edge_times_a)
    all_edge_times_b = np.array(all_edge_times_b)

    print(f"\nProcessed {samples_processed:,} samples")
    print(f"  Matched: {matcher.match_count}, Rejected: {matcher.reject_count}")

    if len(all_delays) == 0:
        print("Error: No valid matches found")
        return 1

    # Print jitter statistics
    print(f"\nJitter Statistics (n={stats.count})")
    print(f"  Mean:   {stats.mean:+.3f} ns")
    print(f"  Std:    {stats.std:.3f} ns")
    print(f"  Min:    {stats.min:.3f} ns")
    print(f"  Max:    {stats.max:.3f} ns")
    print(f"  P50:    {stats.percentile(50):.3f} ns")
    print(f"  P95:    {stats.percentile(95):.3f} ns")
    print(f"  P99:    {stats.percentile(99):.3f} ns")

    # Period analysis
    print("\nPeriod analysis...")
    periods_a = compute_periods(all_edge_times_a, sample_rate)
    periods_b = compute_periods(all_edge_times_b, sample_rate)

    period_stats_a = compute_period_stats(periods_a, pulse_freq)
    period_stats_b = compute_period_stats(periods_b, pulse_freq)
    skew_ppm, skew_ns_per_sec = compute_frequency_skew(periods_a, periods_b)

    print(f"  Channel A: {period_stats_a}")
    print(f"  Channel B: {period_stats_b}")
    print(f"  Frequency skew: {skew_ppm:+.3f} ppm ({skew_ns_per_sec:+.1f} ns/s drift)")

    # Output directory
    output_dir = Path(args.output) if args.output else input_path.parent / f"{input_path.stem}_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save delays
    delay_file = output_dir / 'delays.bin'
    with DelayFileWriter(delay_file) as writer:
        writer.write_batch(all_times, all_delays)
    print(f"\nSaved {writer.count} delays to {delay_file}")

    # Generate delay plots
    plot_histogram(all_delays / 1e9, output_dir / 'histogram.png')
    plot_timeseries(all_delays / 1e9, sample_rate, all_times, output_dir / 'timeseries.png')

    # Generate period plots
    plot_periods(periods_a, periods_b, sample_rate, all_edge_times_a, all_edge_times_b,
                 output_dir / 'periods.png', pulse_freq)
    plot_period_histogram(periods_a, periods_b, output_dir / 'period_histogram.png', pulse_freq)

    # Create JitterStats for HTML report
    jitter_stats = JitterStats(
        count=stats.count,
        mean_ns=stats.mean,
        std_ns=stats.std,
        min_ns=stats.min,
        max_ns=stats.max,
        p50_ns=stats.percentile(50),
        p95_ns=stats.percentile(95),
        p99_ns=stats.percentile(99),
    )

    # Period stats for HTML report
    period_stats_a_dict = {
        'mean_us': period_stats_a.mean_us,
        'std_us': period_stats_a.std_us,
        'freq_hz': period_stats_a.freq_hz,
        'freq_ppm_error': period_stats_a.freq_ppm_error,
    }
    period_stats_b_dict = {
        'mean_us': period_stats_b.mean_us,
        'std_us': period_stats_b.std_us,
        'freq_hz': period_stats_b.freq_hz,
        'freq_ppm_error': period_stats_b.freq_ppm_error,
    }

    # Generate HTML report
    html_path = generate_html_report(
        output_dir,
        jitter_stats,
        period_stats_a=period_stats_a_dict,
        period_stats_b=period_stats_b_dict,
        frequency_skew_ppm=skew_ppm,
        frequency_skew_ns_per_sec=skew_ns_per_sec,
        metadata={'input_file': str(input_path)},
    )

    print(f"Plots saved to {output_dir}/")
    print(f"Open {html_path} in browser for full report")

    return 0


def analyze_edge_files(args):
    """Analyze pre-extracted edge files."""
    from edgeio import EdgeFileReader, read_metadata, EDGE_RISING, EDGE_FALLING
    from analyze.streaming import StreamingMatcher, StreamingStats, DelayFileWriter
    from analyze.report import plot_histogram, plot_timeseries

    input_dir = Path(args.input)

    # Read metadata
    try:
        meta = read_metadata(input_dir)
    except FileNotFoundError:
        print(f"Error: No edges_meta.json found in {input_dir}")
        return 1

    sample_rate = meta['sample_rate']
    pulse_freq = meta.get('pulse_freq', 2000)

    print(f"Analyzing edges from {input_dir}/")
    print(f"  Sample rate: {sample_rate/1e6:.1f} MSps")
    print(f"  Pulse freq: {pulse_freq} Hz")

    # Initialize readers
    reader_ref = EdgeFileReader(input_dir, channel=args.ref_channel)
    reader_target = EdgeFileReader(input_dir, channel=args.target_channel)

    n_ref = reader_ref.edge_count()
    n_target = reader_target.edge_count()
    print(f"  Reference (ch{args.ref_channel}): {n_ref} edges")
    print(f"  Target (ch{args.target_channel}): {n_target} edges")

    if n_ref == 0 or n_target == 0:
        print("Error: No edges to analyze")
        return 1

    # Compute max delay threshold (10% of period)
    period_ns = 1e9 / pulse_freq
    max_delay_ns = period_ns * 0.1

    # Initialize matcher and stats
    matcher = StreamingMatcher(sample_rate=sample_rate, max_delay_ns=max_delay_ns)
    stats = StreamingStats()

    # Output directory
    output_dir = Path(args.output) if args.output else input_dir

    # Process edges
    print(f"\nMatching edges (max delay: {max_delay_ns:.0f}ns)...")

    # Select edge type
    edge_type = EDGE_FALLING if args.edge_type == 'falling' else EDGE_RISING

    # Read all edges (for now - could be streaming later)
    ref_edges = reader_ref.read_all()
    target_edges = reader_target.read_all()

    # Filter by edge type
    ref_mask = ref_edges['type'] == edge_type
    target_mask = target_edges['type'] == edge_type
    ref_times = ref_edges['time'][ref_mask]
    target_times = target_edges['time'][target_mask]

    print(f"  Filtered edges: ref={len(ref_times)}, target={len(target_times)}")

    # Match and collect delays
    all_times = []
    all_delays = []

    for result in matcher.match(ref_times, target_times):
        if not result.rejected:
            all_times.append(result.time_samples)
            all_delays.append(result.delay_ns)
            stats.update(result.delay_ns)

    all_times = np.array(all_times)
    all_delays = np.array(all_delays)

    print(f"  Matched: {matcher.match_count}, Rejected: {matcher.reject_count}")

    if len(all_delays) == 0:
        print("Error: No valid matches found")
        return 1

    # Print statistics
    print(f"\nJitter Statistics (n={stats.count})")
    print(f"  Mean:   {stats.mean:+.3f} ns")
    print(f"  Std:    {stats.std:.3f} ns")
    print(f"  Min:    {stats.min:.3f} ns")
    print(f"  Max:    {stats.max:.3f} ns")
    print(f"  P50:    {stats.percentile(50):.3f} ns")
    print(f"  P95:    {stats.percentile(95):.3f} ns")
    print(f"  P99:    {stats.percentile(99):.3f} ns")

    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save delays
    delay_file = output_dir / 'delays.bin'
    with DelayFileWriter(delay_file) as writer:
        writer.write_batch(all_times, all_delays)
    print(f"\nSaved {writer.count} delays to {delay_file}")

    # Generate plots
    plot_histogram(all_delays / 1e9, output_dir / 'histogram.png')
    plot_timeseries(all_delays / 1e9, sample_rate, all_times, output_dir / 'timeseries.png')
    print(f"Plots saved to {output_dir}/")

    return 0


def cmd_analyze_edges(args):
    """Analyze edge files or raw .cfile and compute jitter statistics."""
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Error: Not found: {input_path}")
        return 1

    if input_path.is_file() and input_path.suffix == '.cfile':
        # Streaming analysis of raw .cfile
        return analyze_cfile_streaming(args)
    elif input_path.is_dir():
        # Existing behavior: read edge files
        return analyze_edge_files(args)
    else:
        print(f"Error: {input_path} is not a .cfile or edge directory")
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="FTS-QA: Fine Time Sync Quality Assurance Testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # analyze command
    p_analyze = subparsers.add_parser('analyze', help='Analyze captured data file')
    p_analyze.add_argument('input', help='Input .cfile path')
    p_analyze.add_argument('-o', '--output', help='Output directory (default: <input>_results/)')
    p_analyze.add_argument('-r', '--sample-rate', type=float, default=10e6,
                          help='Sample rate in Hz (default: 10e6)')
    p_analyze.add_argument('-f', '--pulse-freq', type=float, default=2000,
                          help='Pulse frequency in Hz (default: 2000)')
    p_analyze.add_argument('--edge-type', choices=['rising', 'falling', 'both'],
                          default='falling', help='Edge type to analyze (default: falling)')
    p_analyze.add_argument('--threshold', type=float, default=0.4,
                          help='Threshold for edge detection (default: 0.4)')
    p_analyze.add_argument('--skip', type=float, default=0.1,
                          help='Skip first N seconds (default: 0.1)')
    p_analyze.set_defaults(func=cmd_analyze)

    # capture command
    p_capture = subparsers.add_parser('capture',
        help='Capture from RX (192.168.10.2 with GPSDO)')
    p_capture.add_argument('-o', '--output', required=True, help='Output .cfile path')
    p_capture.add_argument('-n', '--samples', type=float, default=500e6,
                          help='Number of samples (default: 500e6)')
    p_capture.add_argument('-r', '--sample-rate', type=float, default=10e6,
                          help='Sample rate in Hz (default: 10e6)')
    p_capture.add_argument('-f', '--freq', type=float, default=0,
                          help='Center frequency (default: 0)')
    p_capture.add_argument('-g', '--gain', type=float, default=0,
                          help='RX gain (default: 0)')
    p_capture.set_defaults(func=cmd_capture)

    # stream command
    p_stream = subparsers.add_parser('stream',
        help='Continuous capture with live jitter analysis (RX)')
    p_stream.add_argument('-d', '--duration', type=float, default=60,
                         help='Duration in seconds (default: 60)')
    p_stream.add_argument('-r', '--sample-rate', type=float, default=10e6,
                         help='Sample rate in Hz (default: 10e6)')
    p_stream.add_argument('-f', '--freq', type=float, default=0,
                         help='Center frequency (default: 0)')
    p_stream.add_argument('-g', '--gain', type=float, default=0,
                         help='RX gain (default: 0)')
    p_stream.add_argument('--pulse-freq', type=float, default=2000,
                         help='Pulse frequency in Hz (default: 2000)')
    p_stream.add_argument('--min-height', type=float, default=0.5,
                         help='Minimum peak amplitude for edge detection (default: 0.5)')
    p_stream.set_defaults(func=cmd_stream)

    # generate command
    p_generate = subparsers.add_parser('generate',
        help='Generate test signals on TX (192.168.10.3)')
    p_generate.add_argument('-d', '--duration', type=float, default=None,
                           help='Duration in seconds (default: indefinite)')
    p_generate.add_argument('-f', '--pulse-freq', type=float, default=2000,
                           help='Pulse frequency in Hz (default: 2000)')
    p_generate.add_argument('-p', '--phase', type=float, default=0,
                           help='Phase shift in nanoseconds (default: 0)')
    p_generate.add_argument('-j', '--jitter', type=float, default=0,
                           help='Jitter std dev in nanoseconds (default: 0)')
    p_generate.add_argument('-a', '--amplitude', type=float, default=1.0,
                           help='Waveform amplitude 0.0-1.0 (default: 1.0)')
    p_generate.add_argument('-r', '--sample-rate', type=float, default=10e6,
                           help='Sample rate in Hz (default: 10e6)')
    p_generate.add_argument('--no-mimo', action='store_true',
                           help='Use internal clock instead of MIMO from RX')
    p_generate.set_defaults(func=cmd_generate)

    # capture-edges command
    p_capture_edges = subparsers.add_parser('capture-edges',
        help='Capture and detect edges, save to binary files')
    p_capture_edges.add_argument('-o', '--output', required=True,
                                 help='Output directory for edge files')
    p_capture_edges.add_argument('-d', '--duration', type=float, default=60,
                                 help='Duration in seconds (default: 60)')
    p_capture_edges.add_argument('-r', '--sample-rate', type=float, default=10e6,
                                 help='Sample rate in Hz (default: 10e6)')
    p_capture_edges.add_argument('-f', '--freq', type=float, default=0,
                                 help='Center frequency (default: 0)')
    p_capture_edges.add_argument('-g', '--gain', type=float, default=0,
                                 help='RX gain (default: 0)')
    p_capture_edges.add_argument('--pulse-freq', type=float, default=2000,
                                 help='Pulse frequency in Hz (default: 2000)')
    p_capture_edges.add_argument('--threshold', type=float, default=0.4,
                                 help='Threshold for edge detection (default: 0.4)')
    p_capture_edges.add_argument('--skip', type=float, default=0.1,
                                 help='Skip first N seconds (default: 0.1)')
    p_capture_edges.set_defaults(func=cmd_capture_edges)

    # analyze-edges command
    p_analyze_edges = subparsers.add_parser('analyze-edges',
        help='Analyze edge files or raw .cfile (streaming, memory-bounded)')
    p_analyze_edges.add_argument('input', help='Input directory with edge files, or .cfile')
    p_analyze_edges.add_argument('-o', '--output', help='Output directory (default: <input>_results/)')
    p_analyze_edges.add_argument('--ref-channel', type=int, default=0,
                                 help='Reference channel (default: 0)')
    p_analyze_edges.add_argument('--target-channel', type=int, default=1,
                                 help='Target channel (default: 1)')
    p_analyze_edges.add_argument('--edge-type', choices=['rising', 'falling'],
                                 default='falling', help='Edge type to analyze (default: falling)')
    # Options for .cfile streaming analysis
    p_analyze_edges.add_argument('-r', '--sample-rate', type=float, default=10e6,
                                 help='Sample rate in Hz (default: 10e6, for .cfile input)')
    p_analyze_edges.add_argument('-f', '--pulse-freq', type=float, default=2000,
                                 help='Pulse frequency in Hz (default: 2000, for .cfile input)')
    p_analyze_edges.add_argument('--threshold', type=float, default=0.4,
                                 help='Threshold for edge detection (default: 0.4, for .cfile input)')
    p_analyze_edges.add_argument('--skip', type=float, default=0.1,
                                 help='Skip first N seconds (default: 0.1, for .cfile input)')
    p_analyze_edges.set_defaults(func=cmd_analyze_edges)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
