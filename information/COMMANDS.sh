#!/bin/bash
# Quick Reference Commands - PlantSegmentation Project

# ============================================================================
# SETUP & INSTALLATION (Run these first!)
# ============================================================================

# 1. Create Conda environment
conda env create -f environment.yml

# 2. Activate environment
conda activate plantseg

# 3. Install pip dependencies
pip install -r requirements.txt

# 4. Verify setup
python verify_setup.py


# ============================================================================
# DATA PREPARATION (After setup is verified)
# ============================================================================

# Copy dataset from download folder
cp -r ~/Downloads/plantsegv3/* ~/PlantSegmentation/data/raw/

# Verify dataset was copied
ls -la ~/PlantSegmentation/data/raw/

# Check dataset structure
tree -L 3 ~/PlantSegmentation/data/raw/


# ============================================================================
# DEVELOPMENT WORKFLOWS
# ============================================================================

# View project structure
cat PROJECT_STRUCTURE.md

# View setup instructions
cat SETUP.md

# View main configuration
cat configs/default.yaml

# Check status of all files
find . -type f -name "*.py" -o -name "*.md" | sort

# Count lines of code
wc -l src/**/*.py

# Run linter (after development)
flake8 src/

# Format code (after development)
black src/


# ============================================================================
# TRAINING WORKFLOWS (To be implemented)
# ============================================================================

# Prepare dataset (convert COCO to PNG masks)
# python prepare_data.py

# Train model
# python train.py --config configs/default.yaml

# Evaluate model
# python evaluate.py --checkpoint outputs/models/best_model.pth

# Run inference
# python predict.py --image path/to/image.jpg

# Demo application
# python demo.py


# ============================================================================
# USEFUL UTILITIES
# ============================================================================

# List all Python files
find src -name "*.py" | sort

# Check Git status (after git init)
git status

# See what's in data directory
ls -lah data/

# Monitor training with TensorBoard (after training starts)
# tensorboard --logdir=outputs/logs/tensorboard

# Check GPU status (if CUDA available)
nvidia-smi

# Activate Conda environment (anytime)
conda activate plantseg

# Deactivate Conda environment
conda deactivate

# List all Conda environments
conda env list

# Remove environment if needed
# conda remove -n plantseg --all


# ============================================================================
# PROJECT STATISTICS
# ============================================================================

# Total lines of code
echo "Total lines in project:" && wc -l src/**/*.py | tail -1

# File count
echo "Total files:" && find . -type f | wc -l

# Directory count
echo "Total directories:" && find . -type d | wc -l

# Project size
echo "Project size:" && du -sh .


# ============================================================================
# TROUBLESHOOTING
# ============================================================================

# If CUDA issues:
python -c "import torch; print(torch.cuda.is_available())"

# If import errors:
pip install -r requirements.txt --force-reinstall

# If path issues:
cd ~/PlantSegmentation
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Check package imports
python -c "from src.utils import get_logger; print('✓ Imports working')"

# Clear Python cache
find . -type d -name __pycache__ -exec rm -rf {} +
find . -type f -name "*.pyc" -delete

# Reset environment
# conda remove -n plantseg --all
# conda env create -f environment.yml


# ============================================================================
# IMPORTANT NOTES
# ============================================================================

# Always run from project root: ~/PlantSegmentation/
# Always activate environment: conda activate plantseg
# Configuration: edit configs/default.yaml
# Logs saved to: outputs/logs/
# Models saved to: outputs/models/
# See SETUP.md for detailed instructions

# ============================================================================
