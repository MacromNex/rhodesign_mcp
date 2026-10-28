#!/bin/bash
# Quick setup script for RhoDesign_mcp

set -e  # Exit on error

echo "=========================================="
echo "Setting up RhoDesign_mcp..."
echo "=========================================="

# Change to script directory
cd "$(dirname "$0")"

echo ""
echo "[Step 1/4] Running setup command..."
echo "Command: (command -v mamba >/dev/null 2>&1 && mamba create -p ./env python=3.10 pip -y) |..."

(command -v mamba >/dev/null 2>&1 && mamba create -p ./env python=3.10 pip -y) || (command -v conda >/dev/null 2>&1 && conda create -p ./env python=3.10 pip -y) || (echo "Warning: Neither mamba nor conda found, creating venv instead" && python3 -m venv ./env)

echo ""
echo "[Step 2/4] Running setup command..."
echo "Command: ./env/bin/pip install fastmcp==2.14.1 mcp==1.30.0 loguru==0.7.3 pytest==8.3.5"

./env/bin/pip install "fastmcp==2.14.1" "mcp==1.30.0" "loguru==0.7.3" "pytest==8.3.5"

echo ""
echo "[Step 3/4] Running setup command..."
echo "Command: clone pinned RhoDesign and create env_py39"

if [ ! -d repo/RhoDesign/.git ]; then
  mkdir -p repo
  git clone https://github.com/ml4bio/RhoDesign.git repo/RhoDesign
  git -C repo/RhoDesign checkout --detach 70b34f28ae8bb28afd46fc311988ea81dd509af1
fi

if command -v mamba >/dev/null 2>&1; then
  grep -vE 'torch-(cluster|scatter|sparse|spline-conv)' \
    repo/RhoDesign/environment.yml > repo/RhoDesign/environment.mcp.yml
  mamba env create -f repo/RhoDesign/environment.mcp.yml -p ./env_py39 -y
elif command -v conda >/dev/null 2>&1; then
  grep -vE 'torch-(cluster|scatter|sparse|spline-conv)' \
    repo/RhoDesign/environment.yml > repo/RhoDesign/environment.mcp.yml
  conda env create -f repo/RhoDesign/environment.mcp.yml -p ./env_py39 -y
else
  echo "mamba or conda is required to create env_py39" >&2
  exit 1
fi

./env_py39/bin/python -m pip install \
  --find-links "https://data.pyg.org/whl/torch-1.12.1+cu113.html" \
  "torch-scatter==2.1.0" "torch-sparse==0.6.16" \
  "torch-cluster==1.6.0" "torch-spline-conv==1.2.1"

echo ""
echo "[Step 4/4] Running setup command..."
echo "Command: ./env/bin/pip install --ignore-installed fastmcp==2.14.1"

./env/bin/pip install --ignore-installed "fastmcp==2.14.1" "mcp==1.30.0"

echo ""
echo "=========================================="
echo "RhoDesign_mcp setup complete!"
echo "=========================================="
echo ""
echo "To use this MCP with Claude Code:"
echo "  nmcp install RhoDesign_mcp"
echo ""
