This file contains a script for presentation I want to make to show performance of FTS.

# 1 Intro

Ealier this week i have released FTS library, claiming sub-microsecond time syncronization between ESP32 S3 SoCs over Wifi links.
Some have said it is too good to be true and, frankly, I can't shake this feeling too.
Especially considering sub-millisecond is rather conservative statement. In reality P99 jitter is around 50ns.
I have actually measured performance of my test setup using high precision equipment and get the same too-good-to-be-true results.
What do I miss?

# 2 Validation - Setup

The core of my test bed will be a pair of Ettus N210 SDR, equipped with Basix TX/RX daugterboards and GPSDO oscillator.

To measure performance of my FTS devices I only need one N210 with 2 channel receiver. The second N210 with two TX channels will be used as a reference. It will emit pulses with a predefined jitter and offset. During validation these pulses will be captured by the first N210 and we will confirm the measured jitter matches the signal N210-TX has actually sent out. 

Without further adeu let me show the validation setup.
It consists of two N210 units, where TX of one is fed straight into RX of another.
The first unit has GPS recieiver it uses to discipline its clock.
That clock is shared to the second unit, we will use it in for some tests.

# 4 Validation - Sync Clock

In the first test we send 2kHz square pulses from one unit to another, over two channels.
The units are perfectly synced between each other and GPS clock.
You can see the relative delay is very small and distributed normally around 1.6ns with very small deviation.
Pulse periods are also super accurate, the difference is between periods of pulses seen on each channel is below nanosecond.

results/test1-mimo-batch/report.html

# 5 Validation - No sync

The second test is the same, but we break clock syncronisation between the units.
We see the variations in relative delays and pulse periods approximately double, but still stay very small.
This is because N210 has decent oscillator and even without external reference they don't drift much over the time span of this tests, which was aroud 1s.
We will see much longer runs later.

The purpose of these quick tests was to test basic hardware setup and see the impact of clock syncronization.

# 6 FTS - quick peek

And just as a preview, I will show you the same measurements done for FTS testbed.
Here we have 10s worth of data captured and analysed.
The data series on the right shows time sync in action.
We can see devices adjustment is made twice a second (each slave does it independently every second).
In this particulat test run there is no noticeable clock skew, so one can argue the adjustments do more harm than good, but that is a separate story.
The point is mean delay between the pulses is mere 20ns, and there is not much of a spread.

If we look at the plot and the histogram for the period of the pulses, we see a large cluster some 10ns below the nominal period.
There is a bunch of pulses on another side of the green line, this is possible the period dithering in action.

# 7 Validation - not ideal pulses

Now lets go back to our validation setup and send a less perfect signal: intentionally 250ns phase shift and 250ns (stddev) jitter.

python3 src/cli.py generate -h

```
# generate until stopped
python3 src/cli.py generate -p 500 -j 100

# capture data for 1 minute
src/cli.py capture -o data/test10-p+500-j+100 -g 6.5

# analyse the captured data
src/cli.py analyze data/test10-p+500-j+100

Jitter Statistics (n=49800)
  Mean:   +509.950 ns
  Std:    100.484 ns
  Min:    +201.561 ns
  Max:    +858.598 ns
  P50:    +511.488 ns
  P95:    +673.156 ns
  P99:    +739.401 ns

The results of the edge analysis roughly matches our expectations.

And the same, but roughly matching performance of our system

src/cli.py generate -p -18 -j 15
src/cli.py capture -o data/test11-p-18-j+15 -d 60 -g 6.5
src/cli.py analyze data/test11-p-18-j+15

Jitter Statistics (n=49800)
  Mean:   -9.145 ns
  Std:    15.199 ns
  Min:    -63.203 ns
  Max:    +45.624 ns
  P50:    -9.490 ns
  P95:    +15.515 ns
  P99:    +25.471 ns

close enough

# 8 FTS - 4h run

Capture complete:
  Total samples: 144,000,000,000
  Channel A edges: 57600204
  Channel B edges: 57600204
  Output: data/test4-no-mimo-4h/

# FTS - give it a finger

# 9 FTS - Effect of Master loss

Lets see what happens if master disappears.
