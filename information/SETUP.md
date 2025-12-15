# SETUP GUIDE - PlantSegmentation Project

## Quick Start

### Step 1: Create Conda Environment

```bash
# Navigate to project root
cd ~/PlantSegmentation

# Create environment from environment.yml
conda env create -f environment.yml

# Activate environment
conda activate plantseg
```

**Expected output:**
```
Successfully created environment 'plantseg' with Python 3.10, PyTorch 2.0 with CUDA 11.2
```

### Step 2: Install Additional Dependencies

```bash
# Install pip packages
pip install -r requirements.txt

# Verify installation
python verify_setup.py
```

**Expected output:**
```
✓ Setup verification PASSED!
Ready to begin data processing and model training.
```

### Step 3: Copy Dataset

```bash
# Copy raw dataset to project
cp -r ~/Downloads/plantsegv3/* ~/PlantSegmentation/data/raw/

# Verify dataset was copied
ls -la ~/PlantSegmentation/data/raw/
```

**Expected structure:**
```
data/raw/
├── annotation_train.json
├── annotation_val.json
├── annotation_test.json
├── Metadatav2.csv
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── annotations/
    ├── train/
    ├── val/
    └── test/
```

---

## Environment Details

### Hardware Requirements

- **GPU**: NVIDIA T2000 (8 GB VRAM recommended)
- **CPU**: 8+ cores recommended
- **RAM**: 16 GB minimum, 32 GB recommended
- **Storage**: 100 GB (for raw data + processed datasets + models)

### Software Requirements

- **OS**: Ubuntu 20.04 LTS or higher / Windows 10+ / macOS 10.14+
- **CUDA**: 11.2+ (for NVIDIA GPUs)
- **Python**: 3.10
- **Conda**: Latest version

### Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| PyTorch | 2.0 | Deep learning framework |
| TorchVision | 0.15 | Computer vision utilities |
| segmentation-models-pytorch | 0.3.3 | Pre-built segmentation models |
| Albumentations | 1.3.0 | Data augmentation |
| OpenCV | 4.8 | Image processing |
| NumPy | 1.24 | Numerical computing |
| Pandas | 2.0 | Data manipulation |
| PyYAML | 6.0 | Configuration files |
| PyTorch Lightning | 2.0 | Training framework |
| TensorBoard | 2.13 | Visualization |

---

## Verification Commands

After installation, verify everything works:

```bash
# Check Python version
python --version
# Output: Python 3.10.x

# Check PyTorch installation
python -c "import torch; print(f'PyTorch {torch.__version__}')"
# Output: PyTorch 2.0.0+cu112

# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
# Output: CUDA available: True

# Check segmentation-models-pytorch
python -c "import segmentation_models_pytorch as smp; print('✓ segmentation-models-pytorch installed')"
# Output: ✓ segmentation-models-pytorch installed

# Run full setup verification
python verify_setup.py
```

---

## Project Structure Overview

```
PlantSegmentation/
├── data/
│   ├── raw/                    # Original dataset (copy here)
│   ├── processed/              # Converted PNG masks
│   └── cache/                  # Cached features
│
├── src/
│   ├── data/                   # Dataset & DataLoader classes
│   │   ├── __init__.py
│   │   ├── dataset.py         # Custom dataset class
│   │   ├── augmentation.py    # Data augmentation pipeline
│   │   └── dataloader.py      # DataLoader creation
│   │
│   ├── models/                 # Neural network architectures
│   │   ├── __init__.py
│   │   ├── deeplab.py         # DeepLabV3 implementation
│   │   └── losses.py          # Loss functions
│   │
│   ├── training/               # Training & validation code
│   │   ├── __init__.py
│   │   ├── trainer.py         # Training loop
│   │   ├── validator.py       # Validation logic
│   │   └── metrics.py         # Evaluation metrics
│   │
│   ├── inference/              # Prediction & inference
│   │   ├── __init__.py
│   │   ├── predictor.py       # Prediction pipeline
│   │   └── visualizer.py      # Result visualization
│   │
│   └── utils/                  # Utilities
│       ├── __init__.py
│       ├── logger.py          # Logging setup
│       ├── config.py          # Configuration management
│       └── paths.py           # Path management
│
├── configs/
│   └── default.yaml            # Main configuration file
│
├── notebooks/                  # Jupyter notebooks for exploration
│   ├── 01_data_exploration.ipynb
│   ├── 02_visualization.ipynb
│   └── 03_model_analysis.ipynb
│
├── outputs/
│   ├── models/                 # Saved model checkpoints
│   ├── logs/                   # Training logs & TensorBoard
│   ├── predictions/            # Inference results
│   └── visualizations/         # Generated visualizations
│
├── tests/                      # Unit tests
│   ├── test_data.py
│   ├── test_models.py
│   └── test_training.py
│
├── docs/                       # Documentation
│   ├── API.md
│   ├── ARCHITECTURE.md
│   └── TRAINING.md
│
├── environment.yml             # Conda environment specification
├── requirements.txt            # Pip dependencies
├── verify_setup.py            # Setup verification script
├── train.py                    # Main training script
├── evaluate.py                # Evaluation script
├── predict.py                 # Inference script
├── demo.py                    # Demo application
├── README.md                  # Project documentation
├── .gitignore                 # Git ignore patterns
└── PROJECT_STRUCTURE.md       # This structure documentation
```

---

## Common Issues & Solutions

### Issue: CUDA not found
**Solution:**
```bash
# Check CUDA installation
nvcc --version
nvidia-smi

# If not installed, reinstall PyTorch with CPU
conda install pytorch torchvision torchaudio cpuonly -c pytorch
```

### Issue: Out of memory errors during training
**Solution:**
```bash
# Reduce batch size in configs/default.yaml
batch_size: 4  # instead of 8

# Enable gradient accumulation
gradient_accumulation_steps: 2
```

### Issue: Slow data loading
**Solution:**
```bash
# Increase number of workers in configs/default.yaml
num_workers: 8  # (2x number of CPU cores usually optimal)

# Use SSD for faster I/O
# Move data/raw to SSD if available
```

### Issue: Package import errors
**Solution:**
```bash
# Reinstall in correct order
pip install -r requirements.txt --force-reinstall

# Or clear and reinstall environment
conda remove -n plantseg --all
conda env create -f environment.yml
```

---

## Next Steps

1. **Dataset Preparation** (1-2 hours)
   - Run: `python prepare_data.py`
   - Converts COCO polygon masks to PNG format
   - Generates class statistics and mappings

2. **Model Architecture Review** (30 min)
   - Review: `src/models/deeplab.py`
   - Understand multi-task head configuration

3. **Training** (12-24 hours)
   - Run: `python train.py`
   - Monitors: accuracy, F1, IoU, Dice metrics
   - Saves: best checkpoint to `outputs/models/`

4. **Evaluation** (1 hour)
   - Run: `python evaluate.py`
   - Generates: confusion matrix, per-class metrics

5. **Inference** (30 min)
   - Run: `python predict.py --image path/to/image.jpg`
   - Outputs: disease prediction + lesion segmentation visualization

---

## Getting Help

- **Documentation**: See `docs/` folder
- **Code Examples**: See `notebooks/` folder
- **Configuration**: See `configs/default.yaml`
- **Troubleshooting**: See section above

---

## Project Contacts & Resources

- **Dataset Source**: PlantSegV3 dataset
- **Framework**: PyTorch 2.0
- **Architecture**: DeepLabV3 with EfficientNet-B0 backbone
- **Reference Papers**:
  - DeepLabV3: "Rethinking Atrous Convolution for Semantic Image Segmentation"
  - EfficientNet: "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"
