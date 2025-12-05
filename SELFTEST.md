Here we generate square pulses from another N210, optinally using synced clocks.
We expect to see a very low jitter when shared clock is used.
We expect to see a noticeable clock skew without shared clock.

## Test (with clock sync)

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
(.venv) abb@minishuttle:~/fts-qa$ 
(.venv) abb@minishuttle:~/fts-qa$ python3 src/cli.py analyze data/test6-mimo.cfile 
Loading data/test6-mimo.cfile...
Loaded 10,000,000 samples (1.00 seconds)

Signal statistics:
  Channel A: min=-0.803, max=0.797, mean=-0.000, std=0.060
  Channel B: min=-0.788, max=0.788, mean=-0.000, std=0.057
Detecting edges...
  Channel A: 2000 rising, 2000 falling
  Channel B: 2000 rising, 2000 falling
Refining edge timing...
Matching edges...
  Matched 2000 edge pairs

Generating report in data/test6-mimo_results...
Jitter Statistics (n=2000)
  Mean:   +0.250 ns
  Std:    4.994 ns
  Min:    +0.000 ns
  Max:    +100.000 ns
  P50:    +0.000 ns
  P95:    +0.000 ns
  P99:    +0.000 ns
  Phase mean: +0.0002°
  Phase std:  0.0036°

Done. Results saved to data/test6-mimo_results/
```

## Test (no clock sync)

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
(.venv) abb@minishuttle:~/fts-qa$ 
(.venv) abb@minishuttle:~/fts-qa$ 
(.venv) abb@minishuttle:~/fts-qa$ python3 src/cli.py analyze data/test6-no-mimo.cfile 
Loading data/test6-no-mimo.cfile...
Loaded 10,000,000 samples (1.00 seconds)

Signal statistics:
  Channel A: min=-0.805, max=0.799, mean=-0.000, std=0.060
  Channel B: min=-0.790, max=0.788, mean=-0.000, std=0.057
Detecting edges...
  Channel A: 2000 rising, 2000 falling
  Channel B: 2000 rising, 2000 falling
Refining edge timing...
Matching edges...
  Matched 2000 edge pairs

Generating report in data/test6-no-mimo_results...
Jitter Statistics (n=2000)
  Mean:   +2.200 ns
  Std:    14.668 ns
  Min:    +0.000 ns
  Max:    +100.000 ns
  P50:    +0.000 ns
  P95:    +0.000 ns
  P99:    +100.000 ns
  Phase mean: +0.0016°
  Phase std:  0.0106°

Done. Results saved to data/test6-no-mimo_results/
```

## Analysis

Both have 100ns outliers, which means edge detection is not working correctly.
The problem is more pronounced without clock synchromization, probably because of clock drift.

To be fixed ...