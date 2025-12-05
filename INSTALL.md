# Installation

## Prerequisites

- Ubuntu 22.04 (or similar)
- UHD installed: `sudo apt install uhd-host libuhd4.1.0`
- Two USRP N210 units:
  - **RX (192.168.10.2)**: Basic RX daughterboard, GPSDO
  - **TX (192.168.10.3)**: Basic TX daughterboard
  - MIMO cable connecting both units

## Setup

```bash
# Install system packages
sudo apt install python3-uhd

# Create venv with system packages (required for python3-uhd)
python3 -m venv --system-site-packages .venv
source .venv/bin/activate

# Install dependencies (numpy<2 required for UHD compatibility)
pip install -r requirements.txt

# Configure kernel for USRP performance (run once)
sudo ./bin/configure-sysctl.sh
# NB: log out/in or reboot for realtime settings to take effect
```

Optional, verify UHD works:
```bash
python3 -c "import uhd; print('UHD OK')"
```

## Usage

```bash
source .venv/bin/activate

# Generate test signals on TX (uses MIMO clock from RX)
python3 src/cli.py generate -d 10 --phase 100 --jitter 10

# Generate without MIMO sync (internal clock)
python3 src/cli.py generate -d 10 --no-mimo

# Capture from RX
python3 src/cli.py capture -o data/test.cfile -n 100e6

# Analyze captured data
python3 src/cli.py analyze data/test.cfile
```