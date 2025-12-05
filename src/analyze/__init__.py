# Jitter analysis module
from .jitter import compute_delays, compute_phase_error, match_edges
from .stats import compute_stats, JitterStats
from .report import generate_report, save_csv, plot_histogram, plot_timeseries
