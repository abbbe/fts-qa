"""
Edge detection using hysteresis thresholds.

Detects rising and falling edges in AC-coupled pulse signals where:
- Rising edges appear as negative voltage spikes (signal drops below NEG_EDGE)
- Falling edges appear as positive voltage spikes (signal rises above POS_EDGE)
- Signal must return to within RESET_WINDOW before next edge is detected
"""

import numpy as np
import numba as nb

# Default thresholds (volts)
DEFAULT_NEG_EDGE = -0.6    # Rising edge threshold (negative spike)
DEFAULT_POS_EDGE = +0.6    # Falling edge threshold (positive spike)
DEFAULT_RESET_WIN = 0.2    # Must return to ±0.2V before next edge


@nb.njit
def detect_edges(
    x: np.ndarray,
    neg_edge: float = DEFAULT_NEG_EDGE,
    pos_edge: float = DEFAULT_POS_EDGE,
    reset_win: float = DEFAULT_RESET_WIN,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detect rising and falling edges in an AC-coupled pulse signal.

    The signal is AC-coupled, so:
    - Rising edges (LOW→HIGH transitions) appear as negative voltage spikes
    - Falling edges (HIGH→LOW transitions) appear as positive voltage spikes

    Uses hysteresis to avoid multiple triggers from noise:
    - Edge detected when signal crosses threshold
    - Must return within reset_win of zero before next edge can be detected

    Args:
        x: Signal samples (real-valued)
        neg_edge: Threshold for rising edge detection (default -0.6V)
        pos_edge: Threshold for falling edge detection (default +0.6V)
        reset_win: Signal must return within ±reset_win before next edge (default 0.2V)

    Returns:
        Tuple of (rising_indices, falling_indices) as int64 arrays
    """
    N = x.size

    rising = []
    falling = []

    can_rise = True
    can_fall = True

    for i in range(N):
        v = x[i]

        # Reset when signal returns near zero
        if abs(v) < reset_win:
            can_rise = True
            can_fall = True

        # Rising edge (negative-going spike)
        if can_rise and v < neg_edge:
            rising.append(i)
            can_rise = False

        # Falling edge (positive-going spike)
        if can_fall and v > pos_edge:
            falling.append(i)
            can_fall = False

    return np.array(rising), np.array(falling)


def detect_edges_dual(
    chan_a: np.ndarray,
    chan_b: np.ndarray,
    neg_edge: float = DEFAULT_NEG_EDGE,
    pos_edge: float = DEFAULT_POS_EDGE,
    reset_win: float = DEFAULT_RESET_WIN,
) -> dict:
    """
    Detect edges on both channels of a dual-channel capture.

    Args:
        chan_a: Channel A samples (real-valued)
        chan_b: Channel B samples (real-valued)
        neg_edge: Threshold for rising edge detection
        pos_edge: Threshold for falling edge detection
        reset_win: Reset window threshold

    Returns:
        Dict with keys: rising_a, falling_a, rising_b, falling_b
    """
    rising_a, falling_a = detect_edges(chan_a, neg_edge, pos_edge, reset_win)
    rising_b, falling_b = detect_edges(chan_b, neg_edge, pos_edge, reset_win)

    return {
        'rising_a': rising_a,
        'falling_a': falling_a,
        'rising_b': rising_b,
        'falling_b': falling_b,
    }
