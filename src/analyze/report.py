"""
Report generation: CSV export and plotting.
"""

import numpy as np
import csv
import json
from pathlib import Path
from typing import Optional
from .stats import JitterStats


def save_csv(
    delays_seconds: np.ndarray,
    output_path: str | Path,
    times_a: Optional[np.ndarray] = None,
    sample_rate: Optional[float] = None,
) -> None:
    """
    Save delay measurements to CSV file.

    Args:
        delays_seconds: Array of time delays in seconds
        output_path: Path to output CSV file
        times_a: Optional edge times from channel A (in samples)
        sample_rate: Sample rate (needed if times_a provided, to convert to seconds)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)

        if times_a is not None and sample_rate is not None:
            writer.writerow(['time_s', 'delay_ns'])
            for i, delay in enumerate(delays_seconds):
                time_s = times_a[i] / sample_rate if i < len(times_a) else i
                writer.writerow([f'{time_s:.9f}', f'{delay * 1e9:.3f}'])
        else:
            writer.writerow(['index', 'delay_ns'])
            for i, delay in enumerate(delays_seconds):
                writer.writerow([i, f'{delay * 1e9:.3f}'])


def save_summary(
    stats: JitterStats,
    output_path: str | Path,
    metadata: Optional[dict] = None,
) -> None:
    """
    Save statistics summary to JSON file.

    Args:
        stats: JitterStats object
        output_path: Path to output JSON file
        metadata: Optional additional metadata to include
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = stats.to_dict()
    if metadata:
        data['metadata'] = metadata

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)


def plot_histogram(
    delays_seconds: np.ndarray,
    output_path: Optional[str | Path] = None,
    title: str = "Delay Distribution",
    bins: int = 100,
) -> None:
    """
    Plot histogram of delay measurements.

    Args:
        delays_seconds: Array of time delays in seconds
        output_path: Optional path to save figure (displays if None)
        title: Plot title
        bins: Number of histogram bins
    """
    import matplotlib.pyplot as plt

    delays_ns = delays_seconds * 1e9

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(delays_ns, bins=bins, color='steelblue', alpha=0.8, edgecolor='white')
    ax.set_xlabel("Delay (ns)")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    # Add stats annotation
    mean = np.mean(delays_ns)
    std = np.std(delays_ns)
    ax.axvline(mean, color='red', linestyle='--', label=f'Mean: {mean:.2f} ns')
    ax.axvline(mean - std, color='orange', linestyle=':', alpha=0.7)
    ax.axvline(mean + std, color='orange', linestyle=':', alpha=0.7, label=f'±1σ: {std:.2f} ns')
    ax.legend()

    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_timeseries(
    delays_seconds: np.ndarray,
    sample_rate: float,
    times_a: Optional[np.ndarray] = None,
    output_path: Optional[str | Path] = None,
    title: str = "Delay vs Time",
    downsample: int = 1,
) -> None:
    """
    Plot delay measurements over time.

    Args:
        delays_seconds: Array of time delays in seconds
        sample_rate: Sample rate in Hz
        times_a: Optional edge times from channel A (in samples)
        output_path: Optional path to save figure (displays if None)
        title: Plot title
        downsample: Plot every Nth point to reduce density
    """
    import matplotlib.pyplot as plt

    delays_ns = delays_seconds * 1e9

    if times_a is not None:
        time_axis = times_a / sample_rate
    else:
        # Estimate based on pulse rate
        pulse_period = np.median(np.diff(np.arange(len(delays_ns))))
        time_axis = np.arange(len(delays_ns)) * pulse_period / sample_rate

    # Downsample for plotting if needed
    if downsample > 1:
        delays_ns = delays_ns[::downsample]
        time_axis = time_axis[::downsample]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(time_axis, delays_ns, 'b.', markersize=1, alpha=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Delay (ns)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150)
        plt.close()
    else:
        plt.show()


def generate_report(
    delays_seconds: np.ndarray,
    output_dir: str | Path,
    sample_rate: float,
    times_a: Optional[np.ndarray] = None,
    pulse_freq: Optional[float] = None,
    metadata: Optional[dict] = None,
) -> JitterStats:
    """
    Generate complete analysis report with CSV, plots, and summary.

    Args:
        delays_seconds: Array of time delays in seconds
        output_dir: Directory to save all outputs
        sample_rate: Sample rate in Hz
        times_a: Optional edge times from channel A
        pulse_freq: Optional pulse frequency for phase calculations
        metadata: Optional additional metadata

    Returns:
        JitterStats object with computed statistics
    """
    from .stats import compute_stats

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compute stats
    stats = compute_stats(delays_seconds, pulse_freq)

    # Save CSV
    save_csv(delays_seconds, output_dir / "delays.csv", times_a, sample_rate)

    # Save summary JSON
    full_metadata = metadata or {}
    full_metadata['sample_rate'] = sample_rate
    if pulse_freq:
        full_metadata['pulse_freq'] = pulse_freq
    save_summary(stats, output_dir / "summary.json", full_metadata)

    # Generate plots
    plot_histogram(delays_seconds, output_dir / "histogram.png")
    plot_timeseries(delays_seconds, sample_rate, times_a, output_dir / "timeseries.png")

    # Print summary to console
    print(stats)

    return stats
