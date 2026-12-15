#!/usr/bin/env bash
# Download the Olist Brazilian e-commerce dataset from Kaggle into data/raw/.
# Needs a Kaggle API token at ~/.kaggle/kaggle.json (Kaggle: Settings -> API -> Create New Token).
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
  echo "No Kaggle token found at ~/.kaggle/kaggle.json"
  echo "Create one at kaggle.com -> Settings -> API -> Create New Token, then:"
  echo "  mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json"
  exit 1
fi

if ! command -v kaggle >/dev/null 2>&1; then
  echo "Installing the Kaggle command-line tool into the active environment..."
  uv pip install kaggle
fi

mkdir -p data/raw
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip

echo
echo "Files in data/raw:"
ls -1 data/raw
n=$(ls -1 data/raw/*.csv 2>/dev/null | wc -l | tr -d ' ')
if [ "$n" -lt 9 ]; then
  echo "Warning: expected 9 CSV files, found $n."
else
  echo "Done: $n CSV files."
fi
