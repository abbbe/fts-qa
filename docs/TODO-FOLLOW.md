# TODO: Live Follow Mode for analyze-edges

## Goal
Add `--follow` flag to `analyze-edges` to watch edge files in real-time as `capture-edges` writes them.

## Usage
```bash
# Terminal 1: Start capture
fts-qa capture-edges -o data/live-test -d 14400

# Terminal 2: Follow analysis in real-time
fts-qa analyze-edges data/live-test/ --follow

# Ctrl+C to stop following and generate final report
```

## Implementation

### CLI Changes (`src/cli.py`)

1. Add `--follow` argument to `analyze-edges` parser:
   ```python
   p_analyze_edges.add_argument('--follow', '-f', action='store_true',
                                help='Follow edge files in real-time (like tail -f)')
   ```

2. Add `--refresh` argument for update interval:
   ```python
   p_analyze_edges.add_argument('--refresh', type=float, default=1.0,
                                help='Stats refresh interval in seconds (default: 1.0)')
   ```

### New Function: `analyze_edge_files_follow()`

```python
def analyze_edge_files_follow(args):
    """Live-follow edge files and update stats in real-time."""
    import signal
    import sys

    # Setup SIGINT handler for clean exit
    stop_flag = False
    def handle_sigint(sig, frame):
        nonlocal stop_flag
        stop_flag = True
        print("\nStopping... generating final report")

    signal.signal(signal.SIGINT, handle_sigint)

    # Initialize readers with tail mode
    ref_reader = EdgeFileReader(input_dir, channel=args.ref_channel)
    target_reader = EdgeFileReader(input_dir, channel=args.target_channel)

    # Use existing StreamingStats and StreamingMatcher
    stats = StreamingStats()
    matcher = StreamingMatcher(sample_rate, max_delay_ns)

    # Main loop: tail both files
    while not stop_flag:
        # Read new edges from both channels
        for ref_batch in ref_reader.tail(batch_size=1000, timeout=args.refresh):
            # Match with target edges
            # Update stats
            pass

        # Print live stats (overwrite line)
        print(f"\r[{stats.count:,} matches] "
              f"mean={stats.mean:+.1f}ns std={stats.std:.1f}ns "
              f"min={stats.min:.1f}ns max={stats.max:.1f}ns", end='')

    # On Ctrl+C: generate final report
    generate_plots_and_report(...)
```

### Key Components

1. **EdgeFileReader.tail()** - Already implemented in `src/edgeio/edges.py`:
   - Polls file for new data
   - Yields batches as they arrive
   - Supports timeout parameter

2. **StreamingStats** - Already implemented in `src/analyze/streaming.py`:
   - Welford's algorithm for online mean/variance
   - Reservoir sampling for percentiles
   - No memory growth

3. **SIGINT Handler**:
   - Catch Ctrl+C gracefully
   - Set stop flag
   - Generate final report before exit

### Display Options

Option A: Simple line update (minimal)
```
[1,234,567 matches] mean=-12.3ns std=28.1ns min=-164ns max=92ns
```

Option B: Rich terminal UI (future)
- Live histogram
- Scrolling time series
- Requires `rich` or `curses` library

### Edge Cases

1. **Capture not started yet**: Wait for metadata file to appear
2. **Capture finished**: Detect no new data for N seconds, offer to exit
3. **Unequal channel rates**: Buffer management for sync

## Files to Modify

| File | Changes |
|------|---------|
| `src/cli.py` | Add `--follow` flag, `analyze_edge_files_follow()` function |
| `src/edgeio/edges.py` | May need to enhance `tail()` for dual-channel sync |

## Testing

```bash
# Test with existing capture (should process and exit)
fts-qa analyze-edges data/test4-no-mimo-4h/ --follow

# Test with live capture
fts-qa capture-edges -o /tmp/test-follow -d 60 &
fts-qa analyze-edges /tmp/test-follow/ --follow
```
