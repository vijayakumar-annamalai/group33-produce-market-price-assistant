#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "Installing project dependencies..."
python -m pip install -r requirements.txt

echo "Checking GPU availability..."
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"

echo "Environment setup completed."
