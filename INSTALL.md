# Installation

## Prerequisites

- Ubuntu 22.04 (or similar)
- Two USRP N210 units:
  - **RX (192.168.10.2)**: Basic RX daughterboard, GPSDO
  - **TX (192.168.10.3)**: Basic TX daughterboard
  - MIMO cable connecting both units
  - TX outputs directly connected to RX inputs (safe for low power Basic boards)

## Setup

```bash
# Install system packages
sudo apt install uhd-host python3-uhd

# Create venv with system packages (required for python3-uhd)
python3 -m venv --system-site-packages .venv
source .venv/bin/activate

# Install dependencies (numpy<2 required for UHD compatibility)
pip install -r requirements.txt

# Configure kernel for USRP performance (run once)
sudo ./bin/configure-sysctl.sh
# NB: log out/in or reboot for realtime settings to take effect
```