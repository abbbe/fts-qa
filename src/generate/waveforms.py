"""
Waveform generation for test signals.

Generates dual-channel pulse waveforms with configurable:
- Phase shift between channels
- Jitter (random timing variation)
- Drift (linear phase change over time)
"""

import numpy as np
from typing import Optional


def generate_dual_pulses(
    freq: float = 2000.0,
    sample_rate: float = 10e6,
    duration: float = 1.0,
    phase_shift_ns: float = 0.0,
    jitter_std_ns: float = 0.0,
    drift_ns_per_s: float = 0.0,
    pulse_width_samples: int = 50,
    amplitude: float = 1.0,
) -> np.ndarray:
    """
    Generate dual-channel pulse waveform with known phase/jitter.

    Creates a complex signal where:
    - Real (I) = Channel A pulses
    - Imag (Q) = Channel B pulses (with phase shift, jitter, drift)

    Args:
        freq: Pulse frequency in Hz (default: 2000)
        sample_rate: Sample rate in Hz (default: 10 MSps)
        duration: Duration in seconds (default: 1.0)
        phase_shift_ns: Fixed phase shift B-A in nanoseconds (default: 0)
        jitter_std_ns: Gaussian jitter std dev in nanoseconds (default: 0)
        drift_ns_per_s: Linear drift rate in ns/s (default: 0)
        pulse_width_samples: Width of each pulse in samples (default: 50)
        amplitude: Pulse amplitude 0.0-1.0 (default: 1.0)

    Returns:
        Complex64 array with dual-channel pulses
    """
    n_samples = int(duration * sample_rate)
    period_samples = sample_rate / freq

    # Convert time offsets to samples
    phase_shift_samples = phase_shift_ns * 1e-9 * sample_rate
    jitter_std_samples = jitter_std_ns * 1e-9 * sample_rate
    drift_samples_per_sample = drift_ns_per_s * 1e-9  # ns/s * 1e-9 * rate / rate

    # Initialize output
    chan_a = np.zeros(n_samples, dtype=np.float32)
    chan_b = np.zeros(n_samples, dtype=np.float32)

    # Generate pulse positions for channel A
    n_pulses = int(duration * freq) + 1
    pulse_times_a = np.arange(n_pulses) * period_samples

    # Generate channel B times with phase shift, jitter, and drift
    if jitter_std_samples > 0:
        jitter = np.random.normal(0, jitter_std_samples, n_pulses)
    else:
        jitter = np.zeros(n_pulses)

    # Drift: increases linearly with time
    drift = pulse_times_a * drift_ns_per_s * 1e-9 * sample_rate

    pulse_times_b = pulse_times_a + phase_shift_samples + jitter + drift

    # Create pulse shape (raised cosine for smooth edges)
    half_width = pulse_width_samples // 2
    pulse_shape = _raised_cosine_pulse(pulse_width_samples, amplitude)

    # Place pulses in channels
    for t_a in pulse_times_a:
        idx = int(round(t_a))
        if idx - half_width >= 0 and idx + half_width < n_samples:
            start = idx - half_width
            end = start + pulse_width_samples
            chan_a[start:end] += pulse_shape

    for t_b in pulse_times_b:
        idx = int(round(t_b))
        if idx - half_width >= 0 and idx + half_width < n_samples:
            start = idx - half_width
            end = start + pulse_width_samples
            chan_b[start:end] += pulse_shape

    # Combine into complex signal (I=A, Q=B)
    return (chan_a + 1j * chan_b).astype(np.complex64)


def _raised_cosine_pulse(width: int, amplitude: float) -> np.ndarray:
    """Generate a raised cosine pulse shape."""
    t = np.linspace(-np.pi, np.pi, width)
    return (amplitude * 0.5 * (1 + np.cos(t))).astype(np.float32)


def generate_square_pulses(
    freq: float = 2000.0,
    sample_rate: float = 10e6,
    duration: float = 1.0,
    phase_shift_ns: float = 0.0,
    jitter_std_ns: float = 0.0,
    duty_cycle: float = 0.5,
    amplitude: float = 0.8,
    rise_time_samples: int = 5,
) -> np.ndarray:
    """
    Generate dual-channel square wave pulses.

    More realistic simulation of actual FTS pulse signals.

    Args:
        freq: Pulse frequency in Hz
        sample_rate: Sample rate in Hz
        duration: Duration in seconds
        phase_shift_ns: Fixed phase shift B-A in nanoseconds
        jitter_std_ns: Gaussian jitter std dev in nanoseconds
        duty_cycle: Duty cycle (0.0 to 1.0)
        amplitude: Pulse amplitude
        rise_time_samples: Number of samples for rise/fall edges

    Returns:
        Complex64 array with dual-channel square waves
    """
    n_samples = int(duration * sample_rate)
    period_samples = sample_rate / freq
    high_samples = int(period_samples * duty_cycle)

    # Convert to samples
    phase_shift_samples = phase_shift_ns * 1e-9 * sample_rate
    jitter_std_samples = jitter_std_ns * 1e-9 * sample_rate

    n_pulses = int(duration * freq) + 1

    # Initialize
    chan_a = np.zeros(n_samples, dtype=np.float32)
    chan_b = np.zeros(n_samples, dtype=np.float32)

    # Generate jitter
    if jitter_std_samples > 0:
        jitter = np.random.normal(0, jitter_std_samples, n_pulses)
    else:
        jitter = np.zeros(n_pulses)

    # Create edge shape
    edge = np.linspace(0, 1, rise_time_samples).astype(np.float32)

    for i in range(n_pulses):
        # Channel A pulse start
        start_a = int(round(i * period_samples))

        # Channel B pulse start (with shift and jitter)
        start_b = int(round(i * period_samples + phase_shift_samples + jitter[i]))

        # Place channel A pulse
        if start_a >= 0 and start_a + high_samples < n_samples:
            # Rising edge
            if start_a + rise_time_samples < n_samples:
                chan_a[start_a:start_a + rise_time_samples] = edge * amplitude
            # High portion
            h_start = start_a + rise_time_samples
            h_end = start_a + high_samples - rise_time_samples
            if h_start < n_samples and h_end > h_start:
                chan_a[h_start:min(h_end, n_samples)] = amplitude
            # Falling edge
            f_start = start_a + high_samples - rise_time_samples
            if f_start >= 0 and f_start + rise_time_samples < n_samples:
                chan_a[f_start:f_start + rise_time_samples] = edge[::-1] * amplitude

        # Place channel B pulse (same logic)
        if start_b >= 0 and start_b + high_samples < n_samples:
            if start_b + rise_time_samples < n_samples:
                chan_b[start_b:start_b + rise_time_samples] = edge * amplitude
            h_start = start_b + rise_time_samples
            h_end = start_b + high_samples - rise_time_samples
            if h_start < n_samples and h_end > h_start:
                chan_b[h_start:min(h_end, n_samples)] = amplitude
            f_start = start_b + high_samples - rise_time_samples
            if f_start >= 0 and f_start + rise_time_samples < n_samples:
                chan_b[f_start:f_start + rise_time_samples] = edge[::-1] * amplitude

    return (chan_a + 1j * chan_b).astype(np.complex64)


def simulate_ac_coupled(
    waveform: np.ndarray,
    tau_samples: int = 1000,
    gain: float = 10.0,
) -> np.ndarray:
    """
    Simulate AC coupling effect on a waveform.

    AC coupling causes the signal to decay to zero between pulses,
    making edges appear as positive/negative spikes.

    Uses a proper high-pass IIR filter (1st order).

    Args:
        waveform: Input complex waveform
        tau_samples: Time constant in samples
        gain: Output gain to scale spikes to measurable levels

    Returns:
        AC-coupled waveform
    """
    # High-pass filter coefficient
    alpha = tau_samples / (tau_samples + 1.0)

    chan_a = waveform.real.astype(np.float64)
    chan_b = waveform.imag.astype(np.float64)

    # High-pass filter: y[n] = alpha * (y[n-1] + x[n] - x[n-1])
    ac_a = np.zeros_like(chan_a)
    ac_b = np.zeros_like(chan_b)

    for i in range(1, len(chan_a)):
        ac_a[i] = alpha * (ac_a[i-1] + chan_a[i] - chan_a[i-1])
        ac_b[i] = alpha * (ac_b[i-1] + chan_b[i] - chan_b[i-1])

    # Scale output
    ac_a *= gain
    ac_b *= gain

    # Clip to reasonable range
    ac_a = np.clip(ac_a, -1.0, 1.0)
    ac_b = np.clip(ac_b, -1.0, 1.0)

    return (ac_a + 1j * ac_b).astype(np.complex64)
