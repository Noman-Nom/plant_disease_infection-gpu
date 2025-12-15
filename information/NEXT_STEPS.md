# 🚀 NEXT STEPS - PHASE 2: DATA PREPARATION

Excellent! Your dataset is successfully explored and validated. Now let's move to Phase 2.

---

## 📋 Current Status

✅ **Phase 1: Infrastructure Setup** - COMPLETE
- Project structure created (16 directories)
- Environment configured (PyTorch 2.1 + CUDA 11.8)
- All utilities implemented

✅ **Phase 1.5: Dataset Exploration** - COMPLETE
- Dataset analyzed and validated
- Statistics generated
- Quality checks passed

⏳ **Phase 2: Data Preparation** - NEXT
- Convert COCO annotations to usable format
- Generate class mappings
- Create data pipeline

---

## 📊 Dataset Summary

**Total**: 11,458 images with 52,898+ lesion annotations
- **Training**: 7,916 images
- **Validation**: 1,247 images
- **Test**: 2,295 images

**Classes**: 114 disease types across 35 plant species

**Format**: COCO JSON with polygon masks (polygon segmentation annotations)

---

## 🎯 PHASE 2 OBJECTIVES

### Step 1: Data Format Conversion
Convert COCO polygon annotations to PNG masks (pixel-level)

**What to do:**
- Read COCO JSON annotations
- Extract polygon coordinates
- Render polygons to numpy arrays
- Save as PNG masks

**Output:**
```
data/processed/
├── train/
│   ├── images/        # Original RGB images
│   └── masks/         # Corresponding segmentation masks
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

### Step 2: Create Class Mappings
Generate JSON files with class information

**Output files:**
```
configs/class_mapping.json
{
  "disease_id_to_name": { "1": "citrus_canker", ... },
  "disease_name_to_id": { "citrus_canker": 1, ... },
  "plant_id_to_name": { "1": "citrus", ... },
  "statistics": {
    "total_diseases": 114,
    "total_plants": 35,
    "class_distribution": {...}
  }
}
```

### Step 3: Dataset Analysis
Generate detailed statistics

**Output files:**
```
outputs/dataset_statistics.json
- Class distribution by split
- Image statistics (size, aspect ratio)
- Annotation statistics (masks per image)
- Class imbalance analysis
```

---

## 📝 FILES TO CREATE

### 1. `prepare_data.py` (Main script)
```python
Purpose: Main entry point for data preparation

Functions:
  - load_coco_annotations(json_file)
  - convert_polygons_to_masks(polygons, image_shape)
  - process_split(split_name)
  - generate_class_mapping()
  - create_dataset_statistics()

Usage:
  python prepare_data.py --split all
```

### 2. `src/data/coco_utils.py` (Utility module)
```python
Purpose: COCO format handling utilities

Functions:
  - load_coco_json(filepath)
  - parse_coco_format(coco_dict)
  - polygon_to_mask(polygon, shape)
  - mask_from_polygons(polygons_list, shape)
  - validate_coco_format(coco_dict)
```

### 3. `src/data/dataset_stats.py` (Statistics module)
```python
Purpose: Generate dataset statistics

Functions:
  - compute_class_distribution(annotations)
  - compute_image_statistics(image_files)
  - analyze_mask_properties(mask_files)
  - generate_report()
```

---

## 🔧 DETAILED IMPLEMENTATION PLAN

### Week 1 (Phase 2): Data Preparation

**Day 1-2: Polygon to Mask Conversion**
- [ ] Create `prepare_data.py` skeleton
- [ ] Implement polygon rendering (use cv2.drawContours or similar)
- [ ] Process training split
- [ ] Handle edge cases (multiple polygons per image)
- [ ] Test on sample images

**Day 3: Scale to all splits**
- [ ] Process validation split
- [ ] Process test split
- [ ] Add progress bars and logging
- [ ] Verify output masks

**Day 4: Analysis & Statistics**
- [ ] Generate class mappings
- [ ] Compute distribution statistics
- [ ] Create visualization plots
- [ ] Save to JSON/CSV

**Day 5: Quality Assurance**
- [ ] Validate mask quality
- [ ] Check for corruptions
- [ ] Compare with original annotations
- [ ] Create quality report

---

## 💻 CODE SKELETON

Here's what `prepare_data.py` should look like:

```python
#!/usr/bin/env python3
"""
Data Preparation Script
Converts COCO format annotations to PNG masks and prepares data pipeline
"""

import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image

# Configuration
COCO_SPLITS = ['train', 'val', 'test']
DATA_ROOT = Path('data/raw')
OUTPUT_ROOT = Path('data/processed')

def convert_coco_to_masks(split='train'):
    """Convert COCO polygon annotations to PNG masks"""
    
    # Load COCO annotations
    ann_file = DATA_ROOT / f'annotation_{split}.json'
    with open(ann_file) as f:
        coco = json.load(f)
    
    # Create output directory
    output_dir = OUTPUT_ROOT / split / 'masks'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each image
    for img_info in tqdm(coco['images']):
        img_id = img_info['id']
        img_h = img_info['height']
        img_w = img_info['width']
        
        # Initialize mask
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        
        # Get annotations for this image
        anns = [a for a in coco['annotations'] if a['image_id'] == img_id]
        
        # Draw each annotation onto mask
        for ann in anns:
            category_id = ann['category_id']
            polygons = ann['segmentation']
            
            for polygon in polygons:
                coords = np.array(polygon).reshape(-1, 2).astype(np.int32)
                cv2.drawContours(mask, [coords], 0, category_id, -1)
        
        # Save mask
        mask_file = output_dir / f'{img_info["file_name"].split(".")[0]}_mask.png'
        Image.fromarray(mask).save(mask_file)

def main():
    """Main pipeline"""
    for split in COCO_SPLITS:
        print(f"\nProcessing {split} split...")
        convert_coco_to_masks(split)
        print(f"✓ {split} split completed")
    
    print("\n✓ Data preparation complete!")

if __name__ == '__main__':
    main()
```

---

## 📌 KEY CONSIDERATIONS

### 1. Polygon Rendering
- Use OpenCV's `drawContours` for accurate rendering
- Handle multiple polygons per image (overlapping masks)
- Preserve category IDs in mask values

### 2. Mask Format
- Save as 16-bit PNG to preserve class IDs (0-114)
- Background = 0, Classes = 1-114
- Validate mask size matches image size

### 3. Performance
- Process in parallel for speed (use multiprocessing)
- Show progress bars
- Log processing status

### 4. Error Handling
- Check for missing images
- Validate polygon coordinates
- Handle corrupted JSON
- Report issues clearly

---

## 🎯 SUCCESS CRITERIA

After Phase 2, you should have:

✅ PNG mask files for all images
- One mask per image
- Dimensions match original image
- Values represent class IDs (0-114)

✅ Class mapping JSON
- Disease ID ↔ Name mappings
- Statistics for each class
- Train/val/test distribution

✅ Dataset statistics
- Class distribution charts
- Image dimension statistics
- Mask property analysis

✅ Data pipeline ready
- Easy access to images and masks
- Organized directory structure
- Metadata for training

---

## 📚 REFERENCES

**COCO Format**: https://cocodataset.org/#format-data
**OpenCV Contours**: https://docs.opencv.org/master/d3/dc0/group__imgproc__shape.html
**PyTorch Dataset**: https://pytorch.org/tutorials/beginner/data_loading_tutorial.html

---

## 🚀 EXECUTION

When ready to start Phase 2:

```bash
# Activate environment
conda activate plantseg

# Run data preparation
python prepare_data.py --split all

# Check outputs
ls -la data/processed/train/masks/ | head -10

# View statistics
cat outputs/dataset_statistics.json
```

Expected time: 1-2 hours

---

## ✅ CHECKLIST FOR PHASE 2

Before moving to Phase 3 (Model Implementation), ensure:

- [ ] All images copied to `data/raw/`
- [ ] Dataset exploration notebook run successfully
- [ ] COCO annotations validated
- [ ] Mask files generated
- [ ] Class mappings created
- [ ] Statistics generated
- [ ] Data quality verified
- [ ] Directory structure organized
- [ ] No missing files or errors

---

**Status**: Phase 2 Ready to Begin! 🚀

Next: Create `prepare_data.py` and start converting COCO annotations to masks.
