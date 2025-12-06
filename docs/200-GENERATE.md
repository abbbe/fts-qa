```
abb@minishuttle:~/fts-qa$ python3 src/cli.py generate -h
usage: cli.py generate [-h] [-d DURATION] [-f PULSE_FREQ] [-p PHASE] [-j JITTER] [-a AMPLITUDE] [-r SAMPLE_RATE] [--no-mimo]

options:
  -h, --help            show this help message and exit
  -d DURATION, --duration DURATION
                        Duration in seconds (default: indefinite)
  -f PULSE_FREQ, --pulse-freq PULSE_FREQ
                        Pulse frequency in Hz (default: 2000)
  -p PHASE, --phase PHASE
                        Phase shift in nanoseconds (default: 0)
  -j JITTER, --jitter JITTER
                        Jitter std dev in nanoseconds (default: 0)
  -a AMPLITUDE, --amplitude AMPLITUDE
                        Waveform amplitude 0.0-1.0 (default: 1.0)
  -r SAMPLE_RATE, --sample-rate SAMPLE_RATE
                        Sample rate in Hz (default: 10e6)
  --no-mimo             Use internal clock instead of MIMO from RX
```

* Renders the signals into 1s buffer and sends it into UHD.
* Assumes USRP has Basic TX board installed, which treats I and Q as two different channels.
* By default will activate clock sync over MIMO cable
* Jitter cannot exceed 10% of period (will be capped silently).
* The pulses are shifted half a period, the first pulse will start at half a period from the beginning of the waveform. This (along with te 10% jitter cap) was done to make sure the pulses do not end up at the beginning or the end of the buffer and get cut.