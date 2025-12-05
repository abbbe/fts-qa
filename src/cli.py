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

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}")
        return 1

    print(f"Loading {input_path}...")
    data = np.fromfile(input_path, dtype=np.complex64)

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

    # Generate report
    output_dir = Path(args.output) if args.output else input_path.parent / f"{input_path.stem}_results"

    metadata = {
        'input_file': str(input_path),
        'edge_type': args.edge_type,
        'threshold': args.threshold,
        'min_distance': min_distance,
        'detection_method': 'threshold-crossing',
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

    print(f"\nDone. Results saved to {output_dir}/")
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

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
