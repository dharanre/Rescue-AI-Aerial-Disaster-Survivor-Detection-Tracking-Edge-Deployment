#!/usr/bin/env bash
# Raspberry Pi 4 (ARM64, 4GB RAM) setup script for Rescue AI NCNN inference & tracking.
set -euo pipefail

echo "[1/4] Updating system packages for OpenCV and camera support..."
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    python3-venv python3-pip python3-opencv \
    libopenblas0 libgomp1 v4l-utils

echo "[2/4] Creating Python virtual environment..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

python3 -m venv .venv_pi --system-site-packages
source .venv_pi/bin/activate

echo "[3/4] Installing lightweight Pi runtime dependencies (no PyTorch required)..."
pip install --upgrade pip
pip install -r requirements_pi.txt

echo "[4/4] Verifying NCNN and tracker imports..."
python -c "import ncnn, cv2, scipy, yaml, psutil; print('NCNN:', ncnn.__file__)"

echo ""
echo "Setup complete. Run inference + ByteTrack on camera 0 or video:"
echo "  source .venv_pi/bin/activate"
echo "  python src/track.py --model weights/best_ncnn_model --backend ncnn_standalone --source 0 --threads 4"
