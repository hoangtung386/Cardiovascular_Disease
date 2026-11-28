#!/usr/bin/env bash
set -euo pipefail

# Download Kaggle Cardiovascular Disease dataset (sulianova) into data/
# Requires KAGGLE_USERNAME and KAGGLE_KEY (or ~/.kaggle/kaggle.json).

mkdir -p data
if ! command -v kaggle >/dev/null 2>&1; then
  echo "Error: kaggle CLI not found. Install with 'pip install kaggle'." >&2
  exit 1
fi

kaggle datasets download -d sulianova/cardiovascular-disease-dataset -p data --unzip
echo "Downloaded dataset to data/."
