"""
Statistical analysis of jitter measurements.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class JitterStats:
    """Container for jitter statistics."""
    count: int
    mean_ns: float
    std_ns: float
    min_ns: float
    max_ns: float
    p50_ns: float
    p95_ns: float
    p99_ns: float
    phase_mean_deg: Optional[float] = None
    phase_std_deg: Optional[float] = None

    def __str__(self) -> str:
        lines = [
            f"Jitter Statistics (n={self.count})",
            f"  Mean:   {self.mean_ns:+.3f} ns",
            f"  Std:    {self.std_ns:.3f} ns",
            f"  Min:    {self.min_ns:+.3f} ns",
            f"  Max:    {self.max_ns:+.3f} ns",
            f"  P50:    {self.p50_ns:+.3f} ns",
            f"  P95:    {self.p95_ns:+.3f} ns",
            f"  P99:    {self.p99_ns:+.3f} ns",
        ]
        if self.phase_mean_deg is not None:
            lines.append(f"  Phase mean: {self.phase_mean_deg:+.4f}°")
            lines.append(f"  Phase std:  {self.phase_std_deg:.4f}°")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'count': self.count,
            'mean_ns': self.mean_ns,
            'std_ns': self.std_ns,
            'min_ns': self.min_ns,
            'max_ns': self.max_ns,
            'p50_ns': self.p50_ns,
            'p95_ns': self.p95_ns,
            'p99_ns': self.p99_ns,
            'phase_mean_deg': self.phase_mean_deg,
            'phase_std_deg': self.phase_std_deg,
        }


def compute_stats(
    delays_seconds: np.ndarray,
    pulse_freq: Optional[float] = None,
) -> JitterStats:
    """
    Compute jitter statistics from delay measurements.

    Args:
        delays_seconds: Array of time delays in seconds
        pulse_freq: Optional pulse frequency for phase calculations

    Returns:
        JitterStats dataclass with all statistics
    """
    delays_ns = delays_seconds * 1e9

    phase_mean = None
    phase_std = None
    if pulse_freq is not None:
        phase_deg = delays_seconds * pulse_freq * 360.0
        phase_mean = float(np.mean(phase_deg))
        phase_std = float(np.std(phase_deg))

    return JitterStats(
        count=len(delays_ns),
        mean_ns=float(np.mean(delays_ns)),
        std_ns=float(np.std(delays_ns)),
        min_ns=float(np.min(delays_ns)),
        max_ns=float(np.max(delays_ns)),
        p50_ns=float(np.percentile(delays_ns, 50)),
        p95_ns=float(np.percentile(delays_ns, 95)),
        p99_ns=float(np.percentile(delays_ns, 99)),
        phase_mean_deg=phase_mean,
        phase_std_deg=phase_std,
    )


def compute_running_stats(
    delays_seconds: np.ndarray,
    window_size: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute running mean and std over a sliding window.

    Useful for visualizing jitter drift over time.

    Args:
        delays_seconds: Array of time delays in seconds
        window_size: Number of samples per window

    Returns:
        Tuple of (running_mean_ns, running_std_ns)
    """
    delays_ns = delays_seconds * 1e9
    n = len(delays_ns)

    if n < window_size:
        return np.array([np.mean(delays_ns)]), np.array([np.std(delays_ns)])

    n_windows = n // window_size
    means = np.zeros(n_windows)
    stds = np.zeros(n_windows)

    for i in range(n_windows):
        start = i * window_size
        end = start + window_size
        window = delays_ns[start:end]
        means[i] = np.mean(window)
        stds[i] = np.std(window)

    return means, stds
