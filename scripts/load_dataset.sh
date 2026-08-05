#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Define base directory paths
# defind user directory USER_DIR="/user_name"
DATA_DIR="${USER_DIR}/data/ACDC"

echo "=== Starting ACDC Dataset Download ==="
echo "Target Directory: ${DATA_DIR}"

# Create target directory if it doesn't already exist
mkdir -p "${DATA_DIR}"

# Download dataset from Hugging Face via Python snippet
python -c "
import sys
try:
    from huggingface_hub import snapshot_download
except ImportError:
    print('Error: huggingface_hub is not installed. Run: pip install huggingface_hub', file=sys.stderr)
    sys.exit(1)

snapshot_download(
    repo_id='YongchengYAO/ACDC',
    repo_type='dataset',
    local_dir='${DATA_DIR}'
)
"

echo "=== ACDC Dataset Download Complete! ==="