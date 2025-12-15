# ⚠️ ENVIRONMENT SETUP - TROUBLESHOOTING GUIDE

If you're getting conda errors creating the environment, use one of these alternatives:

## Option 1: Simplified Conda Setup (Recommended)

```bash
cd ~/PlantSegmentation

# Create a basic Python 3.10 environment first
conda create -n plantseg python=3.10 -y

# Activate it
conda activate plantseg

# Add PyTorch channel
conda config --env --add channels pytorch

# Install PyTorch (this will handle CUDA automatically)
conda install -y pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch

# Install other dependencies
conda install -y numpy scipy scikit-learn scikit-image pandas matplotlib jupyter black flake8 pyyaml tqdm requests

# Then use pip for ML packages
pip install -r requirements.txt
```

## Option 2: Pure Pip Installation (Fastest)

If conda is giving you persistent issues, just use pip:

```bash
cd ~/PlantSegmentation

# Upgrade pip
python -m pip install --upgrade pip

# Install all packages at once
pip install -r requirements.txt

# Verify installation
python verify_setup.py
```

## Option 3: Using setup_pip.py Script

We've created an automated pip installation script:

```bash
cd ~/PlantSegmentation
python setup_pip.py
```

This will:
1. Upgrade pip to latest version
2. Install all 40+ packages
3. Report any failures
4. Provide fallback instructions

---

## Common Issues & Solutions

### Issue: "HTTP 404 NOT FOUND for channel pytorch"
**Solution**: The conda channels are misconfigured. Use Option 1 (step-by-step) or Option 2 (pip)

### Issue: "UnavailableInvalidChannel"
**Solution**: Same as above - use pip instead

### Issue: Packages fail to install
**Solution**: Run individually:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install segmentation-models-pytorch
pip install albumentations
# etc.
```

### Issue: "Could not solve for environment"
**Solution**: Conda resolver can't find compatible versions. Switch to pip (Option 2)

---

## Recommended: Use Option 2 (Pure Pip)

For your setup, we recommend using **pure pip** since it's faster and more reliable:

```bash
# Quick setup (3 steps)
cd ~/PlantSegmentation
python -m pip install --upgrade pip
pip install -r requirements.txt

# Verify
python verify_setup.py
```

Expected time: 10-15 minutes

---

## After Installation

Once packages are installed (via any method above):

```bash
# 1. Verify setup
python verify_setup.py

# 2. Copy dataset
cp -r ~/Downloads/plantsegv3/* ~/PlantSegmentation/data/raw/

# 3. Begin development
python prepare_data.py  # (to be created)
```

---

## Need Help?

- See `README.md` for project overview
- See `SETUP.md` for detailed instructions  
- Check `verify_setup.py` output for specific errors
- Email/contact if issues persist

---

**Note**: The environment.yml file is maintained for reference, but pip is more reliable for this project configuration.
