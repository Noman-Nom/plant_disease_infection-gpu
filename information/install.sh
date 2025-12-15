#!/bin/bash
# PlantSegmentation - Complete Setup Script
# Run this to install everything

set -e  # Exit on error

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  PlantSegmentation - Complete Installation                    ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

PROJECT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$PROJECT_DIR"

# Step 1: Upgrade pip
echo "[1/5] Upgrading pip..."
python -m pip install --upgrade pip --quiet
echo "✓ Pip upgraded"
echo ""

# Step 2: Install PyTorch with CUDA support
echo "[2/5] Installing PyTorch with CUDA 11.8 support..."
echo "      This may take 5-10 minutes..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 --quiet
echo "✓ PyTorch installed"
echo ""

# Step 3: Install PyYAML (sometimes causes issues, install first)
echo "[3/5] Installing PyYAML..."
pip install PyYAML --quiet
echo "✓ PyYAML installed"
echo ""

# Step 4: Install remaining packages from requirements.txt
echo "[4/5] Installing dependencies from requirements.txt..."
echo "      This may take 10-15 minutes..."
pip install -r requirements.txt --quiet
echo "✓ All dependencies installed"
echo ""

# Step 5: Verify installation
echo "[5/5] Verifying installation..."
python verify_setup.py
echo ""

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  ✅ Installation Complete!                                     ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
echo "Next steps:"
echo "  1. Copy dataset: cp -r ~/Downloads/plantsegv3/* ./data/raw/"
echo "  2. Verify dataset: ls -la ./data/raw/"
echo "  3. Begin development: python prepare_data.py"
echo ""
