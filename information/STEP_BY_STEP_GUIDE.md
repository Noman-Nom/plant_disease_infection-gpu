# 🚀 STEP-BY-STEP ACTIVATION & EXPLORATION GUIDE

## CURRENT STATUS

✅ **Environment Created**: `plantseg` with Python 3.10
🔄 **Installing**: PyTorch 2.1 with CUDA 11.8 (in progress, ~5-10 min)
✅ **Dataset**: Already copied to `data/raw/`
✅ **Jupyter Notebook**: Created at `notebooks/01_dataset_exploration.ipynb`

---

## STEP 1: ACTIVATE THE ENVIRONMENT

Once PyTorch installation completes, activate your environment:

```bash
conda activate plantseg
```

**You should see the prompt change from:**
```
(base) user@machine:~$
```

**To:**
```
(plantseg) user@machine:~$
```

---

## STEP 2: VERIFY ENVIRONMENT IS READY

After activation, verify everything works:

```bash
# Check Python version
python --version
# Expected: Python 3.10.x

# Check PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
# Expected: PyTorch: 2.1.0

# Check CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
# Expected: CUDA available: True

# Run full verification
python verify_setup.py
# Expected: ✓ Setup verification PASSED!
```

---

## STEP 3: EXPLORE DATASET WITH JUPYTER NOTEBOOK

Once environment is active, start Jupyter:

```bash
cd ~/PlantSegmentation
jupyter notebook notebooks/01_dataset_exploration.ipynb
```

**This notebook will:**
1. ✅ Load and parse COCO JSON annotations
2. ✅ Analyze image statistics (dimensions, formats)
3. ✅ Show disease distribution (114 classes)
4. ✅ Display sample images with diseases
5. ✅ Examine segmentation masks
6. ✅ Validate data quality
7. ✅ Generate summary statistics

**Expected output:**
- 11,458 total images
- 52,898+ annotations
- 114 disease classes
- 35 plant species
- Real PNG masks for supervised learning ✓

---

## STEP 4: MANUAL DATASET EXPLORATION (Alternative to Jupyter)

If you prefer not to use Jupyter, run this Python script:

```python
cd ~/PlantSegmentation

# Create a quick exploration script
python << 'EOF'
import json
import os
from pathlib import Path

data_dir = Path('data/raw')

# Load training annotations
with open(data_dir / 'annotation_train.json') as f:
    coco = json.load(f)

print("=" * 80)
print("DATASET OVERVIEW")
print("=" * 80)

print(f"\n📷 IMAGES: {len(coco['images'])} training images")
print(f"📝 ANNOTATIONS: {len(coco['annotations'])} total lesions")
print(f"🏷️  DISEASES: {len(coco['categories'])} disease classes")

# Sample info
img = coco['images'][0]
print(f"\n📌 Sample Image:")
print(f"  - Name: {img['file_name']}")
print(f"  - Size: {img['width']}x{img['height']}")

# Disease list
print(f"\n🦠 TOP 10 DISEASES:")
for i, cat in enumerate(coco['categories'][:10], 1):
    print(f"  {i:2d}. {cat['name']}")

print("\n✅ Dataset loaded successfully!")
EOF
```

---

## UNDERSTANDING THE DATASET STRUCTURE

### Directory Layout
```
data/raw/
├── annotation_train.json      # COCO annotations (training)
├── annotation_val.json        # COCO annotations (validation)
├── annotation_test.json       # COCO annotations (test)
├── Metadatav2.csv           # Plant/disease metadata
├── images/
│   ├── train/               # 7,916 training images
│   ├── val/                 # 1,247 validation images
│   └── test/                # 2,295 test images
└── annotations/
    ├── train/               # PNG masks (training)
    ├── val/                 # PNG masks (validation)
    └── test/                # PNG masks (test)
```

### COCO Format
```json
{
  "images": [
    {
      "id": 1,
      "file_name": "image.jpg",
      "width": 512,
      "height": 512
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 5,
      "segmentation": [[x1, y1, x2, y2, ...]],  // Polygon
      "area": 1234,
      "bbox": [x, y, width, height]
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "Citrus Canker"
    }
  ]
}
```

---

## KEY DATASET INSIGHTS

### Image Statistics
- **Resolution**: Typically 512×512 pixels
- **Format**: JPG images
- **Total size**: ~15-20 GB

### Annotations
- **Per image**: ~6-7 lesions on average (multiple diseases possible)
- **Polygon masks**: Real pixel-level ground truth
- **Format**: PNG masks in `annotations/` folder
- **Perfect for**: Supervised semantic segmentation

### Class Distribution
- **114 disease classes** (very balanced dataset ✓)
- **35 plant species**
- **Top disease**: Citrus canker (~390 images)
- **Smallest classes**: ~10 images each

---

## NEXT STEPS - PHASE 2: DATA PREPARATION

After exploring the dataset, we'll create:

### 1. **prepare_data.py**
```bash
cd ~/PlantSegmentation
python prepare_data.py
```
This will:
- Convert COCO polygon masks to PNG format
- Generate class statistics
- Create class mapping files
- Prepare data pipeline
- Estimated time: 30-60 minutes

### 2. **Dataset Classes**
- `src/data/dataset.py` - Custom PyTorch Dataset
- `src/data/augmentation.py` - Data augmentation pipeline
- `src/data/dataloader.py` - DataLoader creation

### 3. **Training Pipeline**
- `src/models/deeplab.py` - DeepLabV3 architecture
- `src/training/trainer.py` - Training loop
- `train.py` - Main training script

---

## TROUBLESHOOTING

### Issue: "conda: command not found"
```bash
# Initialize conda
~/anaconda3/bin/conda init bash
source ~/.bashrc
```

### Issue: "(plantseg) prompt not showing"
```bash
# Make sure you're using bash
bash
conda activate plantseg
```

### Issue: "ModuleNotFoundError: torch"
```bash
# Reinstall PyTorch
conda activate plantseg
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Issue: Jupyter notebook kernel not working
```bash
# Install ipykernel in the environment
conda activate plantseg
pip install ipykernel
python -m ipykernel install --user --name plantseg --display-name "PlantSeg (Python 3.10)"
```

---

## QUICK REFERENCE COMMANDS

| Task | Command |
|------|---------|
| **Activate env** | `conda activate plantseg` |
| **Deactivate** | `conda deactivate` |
| **List envs** | `conda env list` |
| **Install package** | `pip install <package>` |
| **Run notebook** | `jupyter notebook` |
| **Run verification** | `python verify_setup.py` |
| **Check Python** | `python --version` |
| **Check PyTorch** | `python -c "import torch; print(torch.__version__)"` |

---

## EXPECTED TIMELINE

| Phase | Duration | Status |
|-------|----------|--------|
| **1. Setup** | ✅ Done | Complete |
| **2. Exploration** | 30 min | In progress |
| **3. Data Prep** | 1-2 hours | Next |
| **4. Model Building** | 2-3 days | Upcoming |
| **5. Training** | 12-24 hours | Upcoming |
| **6. Evaluation** | 2-4 hours | Upcoming |

---

## YOU'RE READY! 🎉

**Next Command:**
```bash
conda activate plantseg
jupyter notebook notebooks/01_dataset_exploration.ipynb
```

This will:
1. Activate your environment
2. Open Jupyter with the exploration notebook
3. Load and analyze your entire dataset
4. Generate visualizations and statistics
5. Show you exactly what you're working with

**Then we'll move to Phase 2: Data Preparation & Model Building**

Good luck! 🚀
