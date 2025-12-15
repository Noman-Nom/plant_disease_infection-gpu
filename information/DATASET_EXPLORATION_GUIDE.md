# 🚀 Quick Start - Dataset Exploration

Welcome! Here's how to explore your PlantSegV3 dataset step by step.

## Option 1: Run Everything at Once ⚡ (Recommended)

```bash
cd /home/muhammad-noman/PlantSegmentation
bash scripts/run_all_exploration.sh
```

This runs all 5 exploration scripts and shows a complete dataset analysis.

**Expected time:** 5-10 minutes

---

## Option 2: Run Individual Steps 📊

```bash
cd /home/muhammad-noman/PlantSegmentation

# Step 1: Check dataset structure
python scripts/01_explore_structure.py

# Step 2: Analyze COCO annotations
python scripts/02_explore_annotations.py

# Step 3: Examine images & statistics
python scripts/03_explore_images.py

# Step 4: Check segmentation masks
python scripts/04_explore_masks.py

# Step 5: Generate full report
python scripts/05_full_analysis.py
```

Each script takes 1-2 minutes.

---

## What These Scripts Do

| Script | What it analyzes |
|--------|-----------------|
| **01_explore_structure.py** | Directory structure, file counts, dataset paths |
| **02_explore_annotations.py** | COCO format, disease classes, annotations structure |
| **03_explore_images.py** | Image dimensions, aspect ratios, file sizes |
| **04_explore_masks.py** | PNG masks, pixel values, mask properties |
| **05_full_analysis.py** | Complete report with all statistics and next steps |

---

## Example Output

```
╔════════════════════════════════════════════════════════╗
║   PlantSegV3 Dataset Explorer - Step 1: Directory     ║
╚════════════════════════════════════════════════════════╝

📁 Directory Tree:
/home/muhammad-noman/PlantSegmentation/data/raw/
├── annotation_train.json (45.69 MB) ✓
├── annotation_val.json (7.64 MB) ✓
├── annotation_test.json (13.44 MB) ✓
├── images/
│   ├── train/: 7,916 images
│   ├── val/:   1,247 images
│   ├── test/:  2,295 images
└── annotations/
    ├── train/: 7,916 PNG masks
    ├── val/:   1,247 PNG masks
    ├── test/:  2,295 PNG masks

================================================================================
✅ STEP 1 COMPLETE: Dataset structure verified!
================================================================================
```

---

## Key Dataset Information

After running the scripts, you'll know:

### 📊 Dataset Size
- **Total Images:** 11,458
- **Total Annotations:** 77,394 disease lesions
- **Disease Classes:** 115 different diseases

### 🎯 Data Split
- **Training:** 7,916 images (70%)
- **Validation:** 1,247 images (11%)
- **Test:** 2,295 images (19%)

### 🎨 File Format
- **Images:** JPG format (640×480 px typical)
- **Masks:** PNG format (pixel-level segmentation)
- **Annotations:** COCO JSON format with polygons

### 🔬 Annotation Quality
- **Average annotations per image:** 6.68 lesions
- **Min annotations:** 19 per disease class
- **Max annotations:** 3,044 per disease class

---

## What's Next (Phase 2)

After exploring the dataset, proceed to data preparation:

```bash
# These scripts will prepare data for model training:
python scripts/06_prepare_data.py      # Validate & prepare data
python scripts/07_create_dataset.py    # Create PyTorch Dataset
python scripts/08_create_loaders.py    # Create DataLoaders
```

---

## Troubleshooting

### Issue: Script not found
```bash
# Make sure you're in the right directory:
cd /home/muhammad-noman/PlantSegmentation
```

### Issue: Import errors
```bash
# Make sure dependencies are installed:
pip install numpy pandas pillow

# Or activate your conda environment:
conda activate plantseg
```

### Issue: Dataset not found
```bash
# Verify dataset location:
ls -la data/raw/

# If it's elsewhere, create a symlink:
ln -s /path/to/dataset ./data/raw
```

---

## Need Help?

Check the detailed guide:
```bash
cat scripts/README.md
```

---

**Ready? Let's explore the dataset! 🌾**

Run this command now:
```bash
cd /home/muhammad-noman/PlantSegmentation && bash scripts/run_all_exploration.sh
```
