#!/usr/bin/env python3
"""
Alternative setup script without conda
Install dependencies using pip in current environment
"""

import subprocess
import sys
from pathlib import Path

packages = [
    # Core ML/DL
    "torch==2.1.0",
    "torchvision==0.16.0",
    "torchaudio==2.1.0",
    
    # Scientific computing
    "numpy>=1.24",
    "scipy>=1.10",
    "scikit-learn>=1.3",
    "scikit-image>=0.21",
    "pandas>=2.0",
    "matplotlib>=3.7",
    "seaborn>=0.12",
    
    # Image processing
    "Pillow>=9.5",
    "opencv-python>=4.8",
    "imageio>=2.31",
    
    # Segmentation & DL utilities
    "segmentation-models-pytorch>=0.3.3",
    "albumentations>=1.3",
    "pytorch-lightning>=2.1",
    
    # Logging & monitoring
    "tensorboard>=2.14",
    "wandb>=0.15",
    
    # Utilities
    "PyYAML>=6.0",
    "tqdm>=4.66",
    "requests>=2.31",
    
    # Development
    "jupyter>=1.0",
    "jupyterlab>=3.6",
    "ipython>=8.14",
    "pytest>=7.4",
    "black>=23.7",
    "flake8>=6.0",
]

def main():
    print("=" * 70)
    print("PlantSegmentation - Pip Installation Script")
    print("=" * 70)
    print()
    
    print(f"Python: {sys.version}")
    print(f"Pip: {subprocess.check_output(['pip', '--version']).decode().strip()}")
    print()
    
    print(f"Installing {len(packages)} packages...")
    print("-" * 70)
    
    # Upgrade pip first
    print("Upgrading pip...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    print()
    
    # Install packages
    failed = []
    for i, package in enumerate(packages, 1):
        print(f"[{i}/{len(packages)}] Installing {package}...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "--no-cache-dir", package
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"  ✓ Success")
        except subprocess.CalledProcessError as e:
            print(f"  ✗ Failed: {e}")
            failed.append(package)
        print()
    
    print("=" * 70)
    if failed:
        print(f"⚠️  {len(failed)} package(s) failed to install:")
        for pkg in failed:
            print(f"  - {pkg}")
        print()
        print("Try installing manually:")
        print(f"  pip install {' '.join(failed)}")
    else:
        print("✅ All packages installed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()
