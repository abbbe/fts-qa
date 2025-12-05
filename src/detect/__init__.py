# Pulse detection module
from .edges import (
    detect_edges,
    detect_peaks,
    detect_peaks_dual,
    detect_crossings,
    detect_crossings_dual,
    detect_crossings_streaming,
    StreamingPeakDetector,
    StreamingCrossingDetector,
)
from .interpolate import parabolic_refine
