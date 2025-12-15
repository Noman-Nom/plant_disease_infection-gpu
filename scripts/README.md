# PlantSegV3 Dataset Exploration Scripts

This directory contains Python scripts to explore and analyze the PlantSegV3 dataset step by step.

## Overview

Instead of using a Jupyter notebook, these scripts provide a clean, modular approach to dataset exploration:

- ✅ **No Jupyter notebook errors**
- ✅ **Easy to debug** - each script is independent
- ✅ **Can be run in any terminal/IDE**
- ✅ **Progress tracking** - see what's happening at each step
- ✅ **Modular design** - reuse functions in your own code

## Scripts

### Step 1: Directory Structure
```bash
python scripts/01_explore_structure.py
```
**What it does:**
- Verifies dataset directory structure
- Lists all files and folders
- Checks for annotation JSON files
- Counts images and masks
- Verifies metadata CSV

**Output:** Directory tree and file statistics

---

### Step 2: COCO Annotations
```bash
python scripts/02_explore_annotations.py
```
**What it does:**
- Loads COCO JSON annotation files (train/val/test)
- Shows COCO data structure
- Analyzes dataset splits
- Lists disease categories
- Examines segmentation format

**Output:** Annotation structure and category distribution

---

### Step 3: Images Analysis
```bash
python scripts/03_explore_images.py
```
**What it does:**
- Analyzes image dimensions
- Computes statistics (min/max/mean/std)
- Checks for aspect ratio variations
- Verifies image files exist
- Analyzes file sizes
- Shows annotations per image distribution

**Output:** Image dimension statistics and validation results

---

### Step 4: Segmentation Masks
```bash
python scripts/04_explore_masks.py
```
**What it does:**
- Counts PNG mask files
- Analyzes mask dimensions
- Checks pixel data types
- Examines unique pixel values
- Validates mask file integrity

**Output:** Mask file statistics and pixel value analysis

---

### Step 5: Full Analysis Report
```bash
python scripts/05_full_analysis.py
```
**What it does:**
- Generates comprehensive dataset report
- Combines statistics from all previous steps
- Analyzes class imbalance
- Checks data quality
- Provides actionable next steps

**Output:** Complete dataset analysis report with recommendations

---

## Quick Start

### Option 1: Run All Steps at Once
```bash
bash scripts/run_all_exploration.sh
```

This runs all 5 steps sequentially and provides a final summary.

### Option 2: Run Individual Steps
```bash
# Step 1
python scripts/01_explore_structure.py

# Step 2
python scripts/02_explore_annotations.py

# Step 3
python scripts/03_explore_images.py

# Step 4
python scripts/04_explore_masks.py

# Step 5
python scripts/05_full_analysis.py
```

### Option 3: Run from Python
```python
import sys
sys.path.insert(0, '/home/muhammad-noman/PlantSegmentation')

# Execute scripts
exec(open('scripts/01_explore_structure.py').read())
exec(open('scripts/02_explore_annotations.py').read())
# ... etc
```

## Expected Output

Each script will output:

```
╔════════════════════════════════════════════════════════╗
║                                                        ║
║  PlantSegV3 Dataset Explorer - Step X: [Description] ║
║                                                        ║
╚════════════════════════════════════════════════════════╝

================================================================================
SECTION 1: [DETAILS]
================================================================================

✓ Result 1
✓ Result 2
...

================================================================================
✅ STEP X COMPLETE: [Message]
================================================================================

📝 Next step: Run 'python scripts/0X_explore_*.py'
================================================================================
```

## Dataset Structure Expected

```
data/raw/
├── annotation_train.json    # COCO format annotations
├── annotation_val.json
├── annotation_test.json
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── annotations/
│   ├── train/              # PNG segmentation masks
│   ├── val/
│   └── test/
└── Metadatav2.csv          # Plant and disease metadata
```

## What You'll Learn

After running all scripts:

1. **Dataset Size:** How many images, annotations, diseases
2. **Data Distribution:** Train/val/test split percentages
3. **Disease Classes:** Most common diseases, class imbalance
4. **Image Properties:** Dimensions, aspect ratios, file sizes
5. **Annotations:** Average annotations per image, annotation types
6. **Masks:** Format, dimensions, pixel values
7. **Data Quality:** Missing files, validation results
8. **Recommendations:** Next steps for data preparation

## Requirements

These scripts require:
- Python 3.10+
- numpy
- pandas
- pillow (PIL)
- Project utilities (src.utils.PathManager, src.utils.get_logger)

## Troubleshooting

### Import Error: "src.utils could not be resolved"
```python
# If you get this error, make sure you're running from the project root:
cd /home/muhammad-noman/PlantSegmentation
python scripts/01_explore_structure.py
```

### Dataset not found
```
# Make sure dataset is at:
/home/muhammad-noman/PlantSegmentation/data/raw/

# If you copied it elsewhere, edit the script or create a symlink:
ln -s /path/to/dataset ./data/raw
```

### Out of Memory
If analyzing large datasets causes memory issues, scripts sample first 100-1000 items for efficiency.

## Next Phase: Data Preparation

After exploration, proceed to:

```bash
# These scripts will be created for Phase 2:
python scripts/06_prepare_data.py      # Convert/validate data
python scripts/07_create_dataset.py    # Create PyTorch Dataset
python scripts/08_create_loaders.py    # Create DataLoaders
```

## Tips

- **Redirect output to file:** `python scripts/05_full_analysis.py > analysis_report.txt`
- **Run with verbose logging:** Set environment variables (see logger.py)
- **Use in IDEs:** Copy script code into Jupyter/IPython cells (no kernel issues!)
- **Integrate into pipelines:** Import functions from scripts in your own code

## Support

If you encounter issues:

1. Verify dataset location: `ls -la data/raw/`
2. Check Python version: `python --version`
3. Verify dependencies: `python -c "import numpy, pandas, PIL; print('OK')"`
4. Check logs: Look for `ERROR` or `WARNING` messages in output

---

**Happy exploring! 🌾🔬**
