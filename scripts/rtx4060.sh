#!/bin/bash
# Run in WSL2 or native Linux on the laptop, from the repository checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -F 'RTX 4060'; then
    echo 'RTX 4060 non détectée. Vérifiez le pilote NVIDIA et WSL2.' >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    python3.11 -m venv .venv
fi
source .venv/bin/activate
python -c 'import sys; assert sys.version_info[:2] == (3,11)'
if python -m pip show opencv-python-headless >/dev/null 2>&1; then
    echo 'Créez un environnement propre pour Studio. OpenCV contrib est requis.' >&2
    exit 1
fi
python -m pip install -r backend/requirements.txt 'tensorflow[and-cuda]==2.18.1'
python -m pip check
python -m ai.training.device
