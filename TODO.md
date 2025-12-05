# TODO: Fix Edge Detection Math

## Problem

The current analysis shows ~100ns outliers even with MIMO-synced clocks. This is caused by **sample boundary effects** - when an edge falls near a sample boundary, small timing variations cause it to be detected in different samples.

At 10 MSps:
- 1 sample = 100 ns
- Edge detected at sample N vs N+1 = 100 ns apparent jump

## Root Cause Analysis

The edge detection uses hysteresis thresholds:
1. Wait for signal to cross `neg_edge` (e.g., -0.5)
2. Then wait for signal to cross `pos_edge` (e.g., +0.5)
3. Record the sample index where `pos_edge` is crossed

The problem: if the actual edge timing drifts slightly (due to clock drift or real jitter), the threshold crossing can jump between samples, causing discrete 100ns steps in the measured delay.

## Proposed Solutions

### Option 1: Interpolated Zero-Crossing (Recommended)

Instead of detecting when signal crosses a threshold, find the **zero-crossing** of the edge and interpolate:

```python
def find_zero_crossing(signal, edge_idx, window=5):
    """Find interpolated zero-crossing near detected edge."""
    # Get samples around the edge
    start = max(0, edge_idx - window)
    end = min(len(signal), edge_idx + window)
    segment = signal[start:end]

    # Find where sign changes (zero crossing)
    signs = np.sign(segment)
    zero_crossings = np.where(np.diff(signs) != 0)[0]

    if len(zero_crossings) == 0:
        return float(edge_idx)

    # Linear interpolation between samples
    i = zero_crossings[0] + start
    y0, y1 = signal[i], signal[i+1]
    frac = -y0 / (y1 - y0)  # Linear interpolation to find zero

    return i + frac
```

This gives sub-sample precision without the threshold-crossing jumps.

### Option 2: Parabolic Peak Detection

For AC-coupled signals, edges appear as positive/negative peaks. Find the peak location with sub-sample precision:

```python
def find_peak(signal, edge_idx, window=3):
    """Find peak location using parabolic interpolation."""
    i = edge_idx
    y_m1, y_0, y_p1 = signal[i-1], signal[i], signal[i+1]

    # Parabolic interpolation
    denom = y_m1 - 2*y_0 + y_p1
    if abs(denom) < 1e-10:
        return float(i)

    delta = 0.5 * (y_m1 - y_p1) / denom
    return i + delta
```

We already have `parabolic_refine()` but it's applied to threshold-detected edges. The issue is the initial detection, not the refinement.

### Option 3: Phase Unwrapping

Accept that detected edges may jump by 1 sample, but correct for it:

```python
def unwrap_delays(delays, sample_period):
    """Unwrap delays that jump by ~1 sample period."""
    unwrapped = delays.copy()

    for i in range(1, len(unwrapped)):
        diff = unwrapped[i] - unwrapped[i-1]

        # If jump is close to +/- 1 sample period, correct it
        if diff > sample_period * 0.5:
            unwrapped[i:] -= sample_period
        elif diff < -sample_period * 0.5:
            unwrapped[i:] += sample_period

    return unwrapped
```

This is similar to phase unwrapping in PLLs.

### Option 4: Derivative-Based Edge Detection

Instead of threshold crossing on the signal, use the derivative:

```python
def detect_edges_derivative(signal, threshold=0.1):
    """Detect edges using signal derivative."""
    deriv = np.diff(signal)

    # Find peaks in derivative (= steepest part of edge)
    rising = find_peaks(deriv, height=threshold)
    falling = find_peaks(-deriv, height=threshold)

    return rising, falling
```

The derivative peak is less sensitive to DC offset and threshold placement.

## Recommended Approach

1. **Short term**: Implement Option 3 (phase unwrapping) to clean up the current output
2. **Medium term**: Implement Option 1 (zero-crossing interpolation) for more robust edge timing
3. **Validation**: Test with known phase shifts to verify accuracy

## Implementation Plan

1. Add `unwrap_delays()` to `analyze/jitter.py`
2. Apply unwrapping before computing stats in `cli.py`
3. Test on existing data files to verify improvement
4. Consider adding `--unwrap` flag to control behavior

## Notes

- The 100ns jumps are not "wrong" per se - they reflect the sampling quantization
- For sub-ns jitter measurement, we need sub-sample edge timing
- The parabolic refinement helps but doesn't fix the initial detection problem
- Clock drift makes this worse by causing edges to systematically cross sample boundaries
