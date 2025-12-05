"""
USRP RX/TX using UHD Python API.

Hardware setup:
- RX (192.168.10.2): Receiver with GPSDO, always uses GPSDO clock
- TX (192.168.10.3): Transmitter, can use internal or MIMO clock from RX
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Callable, Optional
from .config import RxConfig, TxConfig


class USRPCapture:
    """
    USRP RX capture from 192.168.10.2 (with GPSDO).

    Uses UHD Python API directly.
    """

    def __init__(
        self,
        sample_rate: float = 10e6,
        freq: float = 0.0,
        gain: float = 0.0,
        channels: Optional[list[int]] = None,
    ):
        """
        Initialize USRP RX capture.

        Args:
            sample_rate: Sample rate in Hz (default: 10 MSps)
            freq: Center frequency in Hz (default: 0 for baseband)
            gain: RX gain in dB (default: 0)
            channels: Channel indices (default: [0])
        """
        self.config = RxConfig(
            sample_rate=sample_rate,
            freq=freq,
            gain=gain,
            channels=channels,
        )
        self._usrp = None
        self._streamer = None

    def _init_usrp(self):
        """Initialize UHD USRP object."""
        if self._usrp is not None:
            return

        import uhd

        print(f"Connecting to RX USRP at {self.config.addr}...")
        self._usrp = uhd.usrp.MultiUSRP(f"addr={self.config.addr}")

        # Set clock/time source (GPSDO)
        print(f"  Clock source: {self.config.clock_source}")
        print(f"  Time source: {self.config.time_source}")
        self._usrp.set_clock_source(self.config.clock_source)
        self._usrp.set_time_source(self.config.time_source)

        # Configure RX
        self._usrp.set_rx_rate(self.config.sample_rate)
        self._usrp.set_rx_freq(uhd.types.TuneRequest(self.config.freq))
        self._usrp.set_rx_gain(self.config.gain)

        print(f"  Sample rate: {self._usrp.get_rx_rate()/1e6:.1f} MSps")
        print(f"  Frequency: {self._usrp.get_rx_freq()/1e6:.1f} MHz")
        print(f"  Gain: {self._usrp.get_rx_gain():.1f} dB")

        # Create RX streamer
        stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
        stream_args.channels = self.config.channels or [0]
        self._streamer = self._usrp.get_rx_stream(stream_args)

    def capture(
        self,
        n_samples: int,
        output_path: str | Path,
        save_metadata: bool = True,
    ) -> None:
        """
        Capture samples to file.

        Args:
            n_samples: Number of samples to capture
            output_path: Path to output .cfile
            save_metadata: Save JSON metadata sidecar
        """
        import uhd

        self._init_usrp()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Capturing {n_samples:,} samples...")

        # Allocate buffer
        buffer_size = min(100000, n_samples)
        recv_buffer = np.zeros(buffer_size, dtype=np.complex64)

        # Start streaming
        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        stream_cmd.num_samps = n_samples
        stream_cmd.stream_now = True
        self._streamer.issue_stream_cmd(stream_cmd)

        # Receive and write directly to file
        metadata = uhd.types.RXMetadata()
        samples_received = 0

        with open(output_path, 'wb') as f:
            while samples_received < n_samples:
                to_receive = min(buffer_size, n_samples - samples_received)
                n = self._streamer.recv(recv_buffer[:to_receive], metadata, 3.0)

                if metadata.error_code == uhd.types.RXMetadataErrorCode.timeout:
                    print("Warning: RX timeout")
                    break
                elif metadata.error_code != uhd.types.RXMetadataErrorCode.none:
                    print(f"Warning: RX error: {metadata.error_code}")

                recv_buffer[:n].tofile(f)
                samples_received += n

                # Progress
                if samples_received % 10000000 == 0:
                    pct = 100 * samples_received / n_samples
                    print(f"  {samples_received:,} / {n_samples:,} ({pct:.0f}%)")

        print(f"Saved {samples_received:,} samples to {output_path}")

        if save_metadata:
            meta_path = output_path.with_suffix('.json')
            meta = {
                'timestamp': datetime.now().isoformat(),
                'n_samples': samples_received,
                'duration_s': samples_received / self.config.sample_rate,
                **self.config.to_dict(),
            }
            with open(meta_path, 'w') as f:
                json.dump(meta, f, indent=2)

    def stream(
        self,
        callback: Callable[[np.ndarray], bool],
        chunk_samples: int = 100000,
        duration: Optional[float] = None,
    ) -> None:
        """
        Stream samples with callback.

        Args:
            callback: Called with each chunk. Return False to stop.
            chunk_samples: Samples per chunk
            duration: Max duration in seconds (None = until callback returns False)
        """
        import uhd
        import time

        self._init_usrp()

        max_samples = int(duration * self.config.sample_rate) if duration else None

        # Start continuous streaming
        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = True
        self._streamer.issue_stream_cmd(stream_cmd)

        metadata = uhd.types.RXMetadata()
        buffer = np.zeros(chunk_samples, dtype=np.complex64)
        samples_received = 0
        start_time = time.time()

        try:
            while True:
                n = self._streamer.recv(buffer, metadata, 3.0)

                if metadata.error_code == uhd.types.RXMetadataErrorCode.timeout:
                    continue
                elif metadata.error_code != uhd.types.RXMetadataErrorCode.none:
                    print(f"Warning: RX error: {metadata.error_code}")
                    continue

                samples_received += n

                if not callback(buffer[:n].copy()):
                    break

                if max_samples and samples_received >= max_samples:
                    break

                if duration and (time.time() - start_time) >= duration:
                    break

        except KeyboardInterrupt:
            print("\nStopping...")

        finally:
            # Stop streaming
            stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
            self._streamer.issue_stream_cmd(stream_cmd)

    def close(self):
        """Release USRP resources."""
        self._streamer = None
        self._usrp = None


class USRPTransmit:
    """
    USRP TX on 192.168.10.3 using UHD Python API.

    Can use internal clock or MIMO clock shared from RX.
    """

    def __init__(
        self,
        sample_rate: float = 10e6,
        freq: float = 0.0,
        use_mimo_clock: bool = True,
    ):
        """
        Initialize USRP TX.

        Args:
            sample_rate: Sample rate in Hz
            freq: Center frequency in Hz
            use_mimo_clock: If True, sync clock from RX via MIMO cable
        """
        self.config = TxConfig(
            sample_rate=sample_rate,
            freq=freq,
            use_mimo_clock=use_mimo_clock,
        )
        self._usrp = None
        self._streamer = None

    def _init_usrp(self):
        """Initialize UHD USRP object."""
        if self._usrp is not None:
            return

        import uhd

        print(f"Connecting to TX USRP at {self.config.addr}...")
        self._usrp = uhd.usrp.MultiUSRP(f"addr={self.config.addr}")

        # Set clock/time source
        if self.config.use_mimo_clock:
            print(f"  Clock source: {self.config.clock_source}")
            print(f"  Time source: {self.config.time_source}")
            self._usrp.set_clock_source(self.config.clock_source)
            self._usrp.set_time_source(self.config.time_source)

        # Configure TX
        self._usrp.set_tx_rate(self.config.sample_rate)
        self._usrp.set_tx_freq(uhd.types.TuneRequest(self.config.freq))

        print(f"  Sample rate: {self._usrp.get_tx_rate()/1e6:.1f} MSps")
        print(f"  Frequency: {self._usrp.get_tx_freq()/1e6:.1f} MHz")

        # Create TX streamer
        stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
        stream_args.channels = [0]
        self._streamer = self._usrp.get_tx_stream(stream_args)

    def transmit_waveform(
        self,
        waveform: np.ndarray,
        duration: Optional[float] = None,
        repeat: bool = False,
    ) -> None:
        """
        Transmit a waveform using UHD Python API.

        Args:
            waveform: Complex64 samples
            duration: Duration in seconds
            repeat: Loop the waveform (requires duration)
        """
        import uhd
        import time

        self._init_usrp()

        # Ensure correct dtype
        if waveform.dtype != np.complex64:
            waveform = waveform.astype(np.complex64)

        metadata = uhd.types.TXMetadata()
        metadata.has_time_spec = False

        # Larger buffer to reduce underruns (100k samples = 10ms at 10 MSps)
        buffer_size = min(100000, len(waveform))
        start_time = time.time()

        print(f"Transmitting {len(waveform):,} samples...")
        if repeat:
            if duration:
                print(f"  Repeating for {duration} seconds")
            else:
                print("  Repeating until Ctrl+C")

        try:
            first_burst = True
            while True:
                # Send waveform
                for i in range(0, len(waveform), buffer_size):
                    chunk = waveform[i:i + buffer_size]
                    metadata.start_of_burst = first_burst and (i == 0)
                    metadata.end_of_burst = False
                    self._streamer.send(chunk, metadata)
                    first_burst = False

                # Check if we should stop
                if not repeat:
                    break
                if duration and (time.time() - start_time) >= duration:
                    break

        except KeyboardInterrupt:
            print("\nStopping...")

        finally:
            # Send end of burst
            metadata.start_of_burst = False
            metadata.end_of_burst = True
            self._streamer.send(np.zeros(1, dtype=np.complex64), metadata)
            print("TX complete.")

    def close(self):
        """Release USRP resources."""
        self._streamer = None
        self._usrp = None
