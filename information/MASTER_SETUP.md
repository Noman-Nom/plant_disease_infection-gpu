# MASTER SETUP GUIDE

## Quick Start (One Command)

```bash
cd ~/PlantSegmentation && bash install.sh
```

This will:
1. Upgrade pip
2. Install PyTorch 2.1 with CUDA 11.8
3. Install all 40+ dependencies
4. Run verification
5. Report success/issues

**Time needed**: 15-20 minutes

---

## What Was Fixed

### Problem
```
UnavailableInvalidChannel: HTTP 404 NOT FOUND for channel pytorch::torchaudio
```

The original `environment.yml` had:
- Invalid conda channel syntax (`pytorch::torchaudio::*=*cuda112*`)
- Outdated CUDA 11.2 packages (no longer available)
- Complex dependency resolution that failed

### Solution
- Updated to modern PyTorch 2.1 with CUDA 11.8
- Created pip-based installation (more reliable)
- Provided 3 installation methods
- Added automated verification

---

## Installation Methods

### Method 1: Automated Script (Easiest)

```bash
cd ~/PlantSegmentation
bash install.sh
```

**Pros**: One command, automatic verification
**Time**: 15-20 minutes

### Method 2: Manual Installation (Most Control)

```bash
cd ~/PlantSegmentation

# 1. Upgrade pip
python -m pip install --upgrade pip

# 2. Install PyTorch with CUDA 11.8
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu118

# 3. Install other packages
pip install -r requirements.txt

# 4. Verify
python verify_setup.py
```

**Pros**: Full control, can monitor each step
**Time**: 20-25 minutes

### Method 3: Python Script

```bash
cd ~/PlantSegmentation
python setup_pip.py
```

**Pros**: Cross-platform, detailed output
**Time**: 20-25 minutes

---

## After Installation

### Step 1: Verify Setup
```bash
python verify_setup.py
```

Expected output:
```
✓ Python Version: 3.10.x
✓ Project Directories: ✓
✓ Dependencies: ✓
✓ CUDA/GPU: ✓
✓ Setup verification PASSED!
```

### Step 2: Copy Dataset
```bash
cp -r ~/Downloads/plantsegv3/* ~/PlantSegmentation/data/raw/
ls -la ~/PlantSegmentation/data/raw/
```

### Step 3: Begin Development
```bash
# Next: Create data preparation script
python prepare_data.py  # (to be created)
```

---

## Troubleshooting

### Issue: `bash: install.sh: Permission denied`
```bash
chmod +x install.sh
bash install.sh
```

### Issue: `ModuleNotFoundError: No module named 'torch'`
```bash
# PyTorch didn't install. Try manual method:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Issue: CUDA not detected
```bash
# Check if CUDA is available:
python -c "import torch; print(torch.cuda.is_available())"

# If False, you can still use CPU:
python -c "import torch; print(f'Device: {torch.device(\"cpu\")}')"
```

### Issue: Specific package fails
```bash
# Install it separately with more verbose output:
pip install <package_name> -v
```

### Issue: Out of disk space
```bash
# PyTorch CUDA wheels are large (~3-4 GB)
# Make sure you have space:
df -h ~
```

---

## What's Different Now

| Aspect | Before | After |
|--------|--------|-------|
| **Installation** | Conda with complex channels | Pip with simple index URL |
| **CUDA Version** | 11.2 (outdated, unavailable) | 11.8 (modern, stable) |
| **PyTorch Version** | 2.0 | 2.1 |
| **Setup Time** | Failed | 15-25 minutes |
| **Installation Method** | 1 option (conda) | 3 options (bash/pip/python) |
| **Verification** | Manual | Automated |

---

## Files Provided

| File | Purpose |
|------|---------|
| `install.sh` | Automated bash installation |
| `setup_pip.py` | Python-based installation |
| `requirements.txt` | Pip package list (updated) |
| `environment.yml` | Conda reference (optional) |
| `ENVIRONMENT_SETUP_GUIDE.md` | Detailed troubleshooting |
| `verify_setup.py` | Setup verification script |

---

## System Requirements

- **OS**: Linux / macOS / Windows 10+
- **Python**: 3.10+
- **pip**: Latest version (upgraded during install)
- **Disk Space**: 50+ GB (for PyTorch + data)
- **GPU**: NVIDIA T2000 (8GB VRAM) - optional but recommended

---

## Support

### For Setup Issues
1. Read `ENVIRONMENT_SETUP_GUIDE.md`
2. Check `verify_setup.py` output
3. Try Method 2 (manual) for more control

### For General Questions
- See `README.md` - Project overview
- See `SETUP.md` - Detailed instructions
- See `PROJECT_STRUCTURE.md` - Directory guide

---

## Next Phase

After installation completes:

1. **Verify**: `python verify_setup.py`
2. **Copy Data**: `cp -r ~/Downloads/plantsegv3/* ./data/raw/`
3. **Prepare**: We'll create `prepare_data.py` to convert COCO → PNG masks
4. **Model**: Implement DeepLabV3 architecture
5. **Train**: Training pipeline
6. **Infer**: Inference and visualization

---

## Quick Reference Commands

```bash
# Check project
ls ~/PlantSegmentation

# Install (choose one method)
bash install.sh                          # Method 1
python -m pip install -r requirements.txt # Method 2
python setup_pip.py                       # Method 3

# Verify
python verify_setup.py

# Check GPU
python -c "import torch; print(torch.cuda.is_available())"

# View docs
cat README.md
cat SETUP.md
cat ENVIRONMENT_SETUP_GUIDE.md
```

---

**Status**: Ready for installation ✅

**Next Command**: 
```bash
cd ~/PlantSegmentation && bash install.sh
```
