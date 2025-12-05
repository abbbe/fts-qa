"""
Report generation: CSV export, plotting, and HTML reports.
"""

import numpy as np
import csv
import json
import base64
from pathlib import Path
from typing import Optional
from datetime import datetime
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


def plot_period_histogram(
    periods_a: np.ndarray,
    periods_b: np.ndarray,
    output_path: Optional[str | Path] = None,
    nominal_freq: float = 2000.0,
    bins: int = 100,
) -> None:
    """
    Plot histogram of periods for both channels.

    Args:
        periods_a: Array of periods for channel A in seconds
        periods_b: Array of periods for channel B in seconds
        output_path: Optional path to save figure
        nominal_freq: Nominal pulse frequency in Hz
        bins: Number of histogram bins
    """
    import matplotlib.pyplot as plt

    periods_a_us = periods_a * 1e6
    periods_b_us = periods_b * 1e6
    nominal_period_us = 1e6 / nominal_freq

    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot both histograms
    ax.hist(periods_a_us, bins=bins, alpha=0.6, color='blue', label='Channel A', edgecolor='white')
    ax.hist(periods_b_us, bins=bins, alpha=0.6, color='red', label='Channel B', edgecolor='white')

    # Add nominal and mean lines
    ax.axvline(nominal_period_us, color='green', linestyle='--', linewidth=2, label=f'Nominal ({nominal_freq} Hz)')
    ax.axvline(np.mean(periods_a_us), color='blue', linestyle=':', linewidth=1.5)
    ax.axvline(np.mean(periods_b_us), color='red', linestyle=':', linewidth=1.5)

    ax.set_xlabel("Period (µs)")
    ax.set_ylabel("Count")
    ax.set_title("Period Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add stats annotation
    stats_text = (
        f"A: {np.mean(periods_a_us):.3f} ± {np.std(periods_a_us):.3f} µs\n"
        f"B: {np.mean(periods_b_us):.3f} ± {np.std(periods_b_us):.3f} µs"
    )
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, verticalalignment='top',
            fontfamily='monospace', fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_periods(
    periods_a: np.ndarray,
    periods_b: np.ndarray,
    sample_rate: float,
    edge_times_a: np.ndarray,
    edge_times_b: np.ndarray,
    output_path: Optional[str | Path] = None,
    nominal_freq: float = 2000.0,
) -> None:
    """
    Plot period measurements for both channels to visualize frequency skew.

    Args:
        periods_a: Array of periods for channel A in seconds
        periods_b: Array of periods for channel B in seconds
        sample_rate: Sample rate in Hz
        edge_times_a: Edge times for channel A in samples
        edge_times_b: Edge times for channel B in samples
        output_path: Optional path to save figure (displays if None)
        nominal_freq: Nominal pulse frequency in Hz
    """
    import matplotlib.pyplot as plt

    periods_a_us = periods_a * 1e6
    periods_b_us = periods_b * 1e6
    nominal_period_us = 1e6 / nominal_freq

    # Time axis (use edge times, skip first since periods are differences)
    time_a = edge_times_a[1:len(periods_a)+1] / sample_rate
    time_b = edge_times_b[1:len(periods_b)+1] / sample_rate

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    # Period vs time for both channels
    ax1 = axes[0]
    ax1.plot(time_a, periods_a_us, 'b.', markersize=1, alpha=0.5, label='Channel A')
    ax1.plot(time_b, periods_b_us, 'r.', markersize=1, alpha=0.5, label='Channel B')
    ax1.axhline(nominal_period_us, color='green', linestyle='--', alpha=0.7, label=f'Nominal ({nominal_freq} Hz)')
    ax1.set_ylabel("Period (µs)")
    ax1.set_title("Pulse Period vs Time")
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    # Period difference (B - A) to show skew
    n = min(len(periods_a), len(periods_b))
    period_diff_ns = (periods_b[:n] - periods_a[:n]) * 1e9
    time_diff = time_a[:n]

    ax2 = axes[1]
    ax2.plot(time_diff, period_diff_ns, 'purple', linewidth=0.5, alpha=0.7)
    ax2.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Period diff B-A (ns)")
    ax2.set_title(f"Period Difference (mean: {np.mean(period_diff_ns):.2f} ns)")
    ax2.grid(True, alpha=0.3)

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


def generate_html_report(
    output_dir: str | Path,
    jitter_stats: JitterStats,
    period_stats_a: Optional[dict] = None,
    period_stats_b: Optional[dict] = None,
    frequency_skew_ppm: Optional[float] = None,
    frequency_skew_ns_per_sec: Optional[float] = None,
    metadata: Optional[dict] = None,
) -> Path:
    """
    Generate an HTML report with all plots and statistics on one page.

    Args:
        output_dir: Directory containing plots (and where report.html will be saved)
        jitter_stats: JitterStats object
        period_stats_a: Optional period stats for channel A
        period_stats_b: Optional period stats for channel B
        frequency_skew_ppm: Optional frequency skew in PPM
        frequency_skew_ns_per_sec: Optional drift rate in ns/s
        metadata: Optional metadata dict

    Returns:
        Path to generated HTML file
    """
    output_dir = Path(output_dir)

    def embed_image(filename: str) -> str:
        """Embed image as base64 data URI."""
        img_path = output_dir / filename
        if not img_path.exists():
            return ""
        with open(img_path, 'rb') as f:
            data = base64.b64encode(f.read()).decode('utf-8')
        return f'data:image/png;base64,{data}'

    # Build HTML
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    input_file = metadata.get('input_file', 'Unknown') if metadata else 'Unknown'

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FTS-QA Analysis Report</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
            color: #333;
        }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .header {{ background: #fff; padding: 20px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin-bottom: 20px; }}
        .stats-card {{ background: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .stats-card h3 {{ margin-top: 0; color: #2980b9; }}
        .stat-row {{ display: flex; justify-content: space-between; padding: 5px 0; border-bottom: 1px solid #eee; }}
        .stat-label {{ color: #666; }}
        .stat-value {{ font-weight: 600; font-family: 'SF Mono', Monaco, monospace; }}
        .plot-container {{ background: #fff; padding: 20px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .plot-container img {{ width: 100%; height: auto; }}
        .plot-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); gap: 20px; }}
        .metadata {{ font-size: 0.9em; color: #666; }}
        .highlight {{ background: #e8f4f8; padding: 2px 6px; border-radius: 3px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>FTS-QA Analysis Report</h1>
        <p class="metadata">
            <strong>Input:</strong> {input_file}<br>
            <strong>Generated:</strong> {timestamp}
        </p>
    </div>

    <div class="stats-grid">
        <div class="stats-card">
            <h3>Jitter Statistics</h3>
            <div class="stat-row"><span class="stat-label">Count</span><span class="stat-value">{jitter_stats.count:,}</span></div>
            <div class="stat-row"><span class="stat-label">Mean</span><span class="stat-value">{jitter_stats.mean_ns:+.3f} ns</span></div>
            <div class="stat-row"><span class="stat-label">Std Dev</span><span class="stat-value">{jitter_stats.std_ns:.3f} ns</span></div>
            <div class="stat-row"><span class="stat-label">Min</span><span class="stat-value">{jitter_stats.min_ns:+.3f} ns</span></div>
            <div class="stat-row"><span class="stat-label">Max</span><span class="stat-value">{jitter_stats.max_ns:+.3f} ns</span></div>
            <div class="stat-row"><span class="stat-label">P50 (Median)</span><span class="stat-value">{jitter_stats.p50_ns:+.3f} ns</span></div>
            <div class="stat-row"><span class="stat-label">P95</span><span class="stat-value">{jitter_stats.p95_ns:+.3f} ns</span></div>
            <div class="stat-row"><span class="stat-label">P99</span><span class="stat-value">{jitter_stats.p99_ns:+.3f} ns</span></div>
'''

    if jitter_stats.phase_mean_deg is not None:
        html += f'''            <div class="stat-row"><span class="stat-label">Phase Mean</span><span class="stat-value">{jitter_stats.phase_mean_deg:+.4f}°</span></div>
            <div class="stat-row"><span class="stat-label">Phase Std</span><span class="stat-value">{jitter_stats.phase_std_deg:.4f}°</span></div>
'''

    html += '''        </div>
'''

    # Period stats cards
    if period_stats_a:
        html += f'''        <div class="stats-card">
            <h3>Channel A Period</h3>
            <div class="stat-row"><span class="stat-label">Mean Period</span><span class="stat-value">{period_stats_a['mean_us']:.3f} µs</span></div>
            <div class="stat-row"><span class="stat-label">Std Dev</span><span class="stat-value">{period_stats_a['std_us']:.3f} µs</span></div>
            <div class="stat-row"><span class="stat-label">Frequency</span><span class="stat-value">{period_stats_a['freq_hz']:.6f} Hz</span></div>
            <div class="stat-row"><span class="stat-label">Error from Nominal</span><span class="stat-value">{period_stats_a['freq_ppm_error']:+.1f} ppm</span></div>
        </div>
'''

    if period_stats_b:
        html += f'''        <div class="stats-card">
            <h3>Channel B Period</h3>
            <div class="stat-row"><span class="stat-label">Mean Period</span><span class="stat-value">{period_stats_b['mean_us']:.3f} µs</span></div>
            <div class="stat-row"><span class="stat-label">Std Dev</span><span class="stat-value">{period_stats_b['std_us']:.3f} µs</span></div>
            <div class="stat-row"><span class="stat-label">Frequency</span><span class="stat-value">{period_stats_b['freq_hz']:.6f} Hz</span></div>
            <div class="stat-row"><span class="stat-label">Error from Nominal</span><span class="stat-value">{period_stats_b['freq_ppm_error']:+.1f} ppm</span></div>
        </div>
'''

    if frequency_skew_ppm is not None:
        html += f'''        <div class="stats-card">
            <h3>Frequency Skew</h3>
            <div class="stat-row"><span class="stat-label">Skew (B vs A)</span><span class="stat-value highlight">{frequency_skew_ppm:+.4f} ppm</span></div>
            <div class="stat-row"><span class="stat-label">Drift Rate</span><span class="stat-value highlight">{frequency_skew_ns_per_sec:+.1f} ns/s</span></div>
        </div>
'''

    html += '''    </div>

    <h2>Delay Analysis</h2>
    <div class="plot-row">
'''

    # Embed plots
    histogram_data = embed_image('histogram.png')
    if histogram_data:
        html += f'''        <div class="plot-container">
            <h3>Delay Distribution</h3>
            <img src="{histogram_data}" alt="Delay Histogram">
        </div>
'''

    timeseries_data = embed_image('timeseries.png')
    if timeseries_data:
        html += f'''        <div class="plot-container">
            <h3>Delay vs Time</h3>
            <img src="{timeseries_data}" alt="Delay Timeseries">
        </div>
'''

    html += '''    </div>

    <h2>Period Analysis</h2>
    <div class="plot-row">
'''

    periods_data = embed_image('periods.png')
    if periods_data:
        html += f'''        <div class="plot-container">
            <h3>Period vs Time</h3>
            <img src="{periods_data}" alt="Period Timeseries">
        </div>
'''

    period_hist_data = embed_image('period_histogram.png')
    if period_hist_data:
        html += f'''        <div class="plot-container">
            <h3>Period Distribution</h3>
            <img src="{period_hist_data}" alt="Period Histogram">
        </div>
'''

    html += '''    </div>
</body>
</html>
'''

    # Write HTML file
    report_path = output_dir / 'report.html'
    with open(report_path, 'w') as f:
        f.write(html)

    return report_path
