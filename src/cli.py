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
    from detect import detect_edges, parabolic_refine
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

    # Detect edges
    print("Detecting edges...")
    rising_a, falling_a = detect_edges(
        chan_a,
        neg_edge=args.neg_edge,
        pos_edge=args.pos_edge,
        reset_win=args.reset_win,
    )
    rising_b, falling_b = detect_edges(
        chan_b,
        neg_edge=args.neg_edge,
        pos_edge=args.pos_edge,
        reset_win=args.reset_win,
    )

    print(f"  Channel A: {len(rising_a)} rising, {len(falling_a)} falling")
    print(f"  Channel B: {len(rising_b)} rising, {len(falling_b)} falling")

    # Select which edge type to analyze
    if args.edge_type == 'rising':
        edges_a, edges_b = rising_a, rising_b
    elif args.edge_type == 'falling':
        edges_a, edges_b = falling_a, falling_b
    else:  # both - use rising
        edges_a, edges_b = rising_a, rising_b

    if len(edges_a) == 0 or len(edges_b) == 0:
        print("Error: No edges detected. Check thresholds.")
        return 1

    # Refine timing
    print("Refining edge timing...")
    times_a = parabolic_refine(chan_a, edges_a)
    times_b = parabolic_refine(chan_b, edges_b)

    # Match edges and compute delays
    print("Matching edges...")
    matched_a, matched_b, delays = match_edges(times_a, times_b, args.sample_rate)
    print(f"  Matched {len(delays)} edge pairs")

    # Generate report
    output_dir = Path(args.output) if args.output else input_path.parent / f"{input_path.stem}_results"

    metadata = {
        'input_file': str(input_path),
        'edge_type': args.edge_type,
        'neg_edge': args.neg_edge,
        'pos_edge': args.pos_edge,
        'reset_win': args.reset_win,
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
    """Continuous capture with live feedback"""
    print("Streaming mode not yet implemented.")
    print("Use 'capture' for batch capture.")
    return 1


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
                          default='rising', help='Edge type to analyze (default: rising)')
    p_analyze.add_argument('--neg-edge', type=float, default=-0.5,
                          help='Rising edge threshold (default: -0.5)')
    p_analyze.add_argument('--pos-edge', type=float, default=0.5,
                          help='Falling edge threshold (default: 0.5)')
    p_analyze.add_argument('--reset-win', type=float, default=0.2,
                          help='Reset window threshold (default: 0.2)')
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
        help='Continuous capture with live feedback (RX)')
    p_stream.add_argument('-o', '--output', required=True, help='Output directory')
    p_stream.add_argument('-d', '--duration', type=float, default=60,
                         help='Duration in seconds (default: 60)')
    p_stream.add_argument('--feedback', choices=['terminal', 'plot', 'log'],
                         default='terminal', help='Feedback mode (default: terminal)')
    p_stream.add_argument('-r', '--sample-rate', type=float, default=10e6,
                         help='Sample rate in Hz (default: 10e6)')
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
