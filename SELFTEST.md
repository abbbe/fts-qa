# Perfectly synced pulses

Here we generate square pulses from another N210, with and without synced clocks.
We expect to see a very low jitter and absolutely no clock skew when shared clock is used.
We expect to see a noticeable clock skew without shared clock.

## With clock sync

```bash
abb@minishuttle:~/fts-qa$ python3 src/cli.py generate 
Generating 50% duty cycle square wave:
  Pulse freq:  2.0 kHz
  Phase shift: 0 ns
  Jitter std:  0 ns
  Amplitude:   1.0
  Duration:    indefinite (Ctrl+C to stop)
  MIMO clock:  True
Connecting to TX USRP at 192.168.10.3...
[INFO] [UHD] linux; GNU C++ version 11.2.0; Boost_107400; UHD_4.1.0.5-3
[INFO] [USRP2] Opening a USRP2/N-Series device...
[INFO] [USRP2] Current recv frame size: 1472 bytes
[INFO] [USRP2] Current send frame size: 1472 bytes
  Clock source: mimo
  Time source: mimo
  Sample rate: 10.0 MSps
  Frequency: 0.0 MHz
Transmitting 10,000,000 samples...
  Repeating until Ctrl+C
...
```

```bash
(.venv) abb@minishuttle:~/fts-qa$ python3 src/cli.py capture -o data/test6-mimo.cfile -n 10e6 -g 6.5
Capturing 10,000,000 samples to data/test6-mimo.cfile...
Connecting to RX USRP at 192.168.10.2...
[INFO] [UHD] linux; GNU C++ version 11.2.0; Boost_107400; UHD_4.1.0.5-3
[INFO] [USRP2] Opening a USRP2/N-Series device...
[INFO] [USRP2] Current recv frame size: 1472 bytes
[INFO] [USRP2] Current send frame size: 1472 bytes
[INFO] [USRP2] Detecting internal GPSDO.... 
[INFO] [GPS] Found an internal GPSDO: Jackson-Labs, FireFly , Firmware Rev 0.928
[INFO] [USRP2] Setting references to the internal GPSDO
  Clock source: gpsdo
  Time source: gpsdo
  Sample rate: 10.0 MSps
  Frequency: 0.0 MHz
  Gain: 6.5 dB
Capturing 10,000,000 samples...
  10,000,000 / 10,000,000 (100%)
Saved 10,000,000 samples to data/test6-mimo.cfile
Done.

abb@minishuttle:~/fts-qa$ python3 src/cli.py analyze data/test6-mimo.cfile
Loading data/test6-mimo.cfile...
Skipped first 0.1s (1,000,000 samples)
Loaded 9,000,000 samples (0.90 seconds)

Signal statistics:
  Channel A: min=-0.795, max=0.794, mean=-0.000, std=0.060
  Channel B: min=-0.784, max=0.783, mean=-0.000, std=0.057
Detecting edges (threshold crossing, threshold=0.4, min_distance=2000)...
  Channel A: 1800 rising, 1800 falling
  Channel B: 1800 rising, 1800 falling
Matching edges...
  Matched 1800 edge pairs

Period analysis...
  Channel A: Period: 500.000 ± 0.000 µs (2000.000001 Hz, +0.0 ppm)
  Channel B: Period: 500.000 ± 0.000 µs (2000.000000 Hz, +0.0 ppm)
  Frequency skew: -0.000 ppm (-0.1 ns/s drift)

Generating report in data/test6-mimo_results...
Jitter Statistics (n=1800)
  Mean:   +1.585 ns
  Std:    0.111 ns
  Min:    +1.252 ns
  Max:    +1.935 ns
  P50:    +1.586 ns
  P95:    +1.773 ns
  P99:    +1.831 ns
  Phase mean: +0.0011°
  Phase std:  0.0001°

Done. Results saved to data/test6-mimo_results/
```

## Without clock sync

```bash
abb@minishuttle:~/fts-qa$ python3 src/cli.py generate --no-mimo
Generating 50% duty cycle square wave:
  Pulse freq:  2.0 kHz
  Phase shift: 0 ns
  Jitter std:  0 ns
  Amplitude:   1.0
  Duration:    indefinite (Ctrl+C to stop)
  MIMO clock:  False
Connecting to TX USRP at 192.168.10.3...
[INFO] [UHD] linux; GNU C++ version 11.2.0; Boost_107400; UHD_4.1.0.5-3
[INFO] [USRP2] Opening a USRP2/N-Series device...
[INFO] [USRP2] Current recv frame size: 1472 bytes
[INFO] [USRP2] Current send frame size: 1472 bytes
  Sample rate: 10.0 MSps
  Frequency: 0.0 MHz
Transmitting 10,000,000 samples...
  Repeating until Ctrl+C
...
```

```bash
(.venv) abb@minishuttle:~/fts-qa$ python3 src/cli.py capture -o data/test6-no-mimo.cfile -n 10e6 -g 6.5
Capturing 10,000,000 samples to data/test6-no-mimo.cfile...
Connecting to RX USRP at 192.168.10.2...
[INFO] [UHD] linux; GNU C++ version 11.2.0; Boost_107400; UHD_4.1.0.5-3
[INFO] [USRP2] Opening a USRP2/N-Series device...
[INFO] [USRP2] Current recv frame size: 1472 bytes
[INFO] [USRP2] Current send frame size: 1472 bytes
[INFO] [USRP2] Detecting internal GPSDO.... 
[INFO] [GPS] Found an internal GPSDO: Jackson-Labs, FireFly , Firmware Rev 0.928
[INFO] [USRP2] Setting references to the internal GPSDO
  Clock source: gpsdo
  Time source: gpsdo
  Sample rate: 10.0 MSps
  Frequency: 0.0 MHz
  Gain: 6.5 dB
Capturing 10,000,000 samples...
  10,000,000 / 10,000,000 (100%)
Saved 10,000,000 samples to data/test6-no-mimo.cfile
Done.

abb@minishuttle:~/fts-qa$ python3 src/cli.py analyze data/test6-no-mimo.cfile
Loading data/test6-no-mimo.cfile...
Skipped first 0.1s (1,000,000 samples)
Loaded 9,000,000 samples (0.90 seconds)

Signal statistics:
  Channel A: min=-0.802, max=0.799, mean=-0.000, std=0.060
  Channel B: min=-0.790, max=0.788, mean=-0.000, std=0.057
Detecting edges (threshold crossing, threshold=0.4, min_distance=2000)...
  Channel A: 1800 rising, 1800 falling
  Channel B: 1800 rising, 1800 falling
Matching edges...
  Matched 1800 edge pairs

Period analysis...
  Channel A: Period: 500.000 ± 0.000 µs (1999.999279 Hz, -0.4 ppm)
  Channel B: Period: 500.000 ± 0.000 µs (1999.999276 Hz, -0.4 ppm)
  Frequency skew: -0.002 ppm (-1.6 ns/s drift)

Generating report in data/test6-no-mimo_results...
Jitter Statistics (n=1800)
  Mean:   +1.460 ns
  Std:    0.468 ns
  Min:    +0.502 ns
  Max:    +2.470 ns
  P50:    +1.447 ns
  P95:    +2.163 ns
  P99:    +2.287 ns
  Phase mean: +0.0011°
  Phase std:  0.0003°

Done. Results saved to data/test6-no-mimo_results/
```