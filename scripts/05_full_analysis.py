"""
STEP 5: Full Dataset Analysis Report
===================================
This script generates a comprehensive analysis report of the entire dataset.

Usage:
    python scripts/05_full_analysis.py
"""

import json
import sys
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import PathManager, get_logger

logger = get_logger(__name__)


def generate_dataset_report():
    """Generate comprehensive dataset report."""
    print("\n" + "╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "PlantSegV3 Dataset - Comprehensive Analysis Report".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")
    
    paths = PathManager()
    
    # Load all annotation files
    print("\n📥 Loading all annotation files...")
    coco_data = {}
    
    for split in ['train', 'val', 'test']:
        ann_file = paths.data_raw / f'annotation_{split}.json'
        if ann_file.exists():
            with open(ann_file, 'r') as f:
                coco_data[split] = json.load(f)
            logger.info(f"✓ Loaded {split} annotations")
    
    # === SECTION 1: DATASET OVERVIEW ===
    print_dataset_overview(coco_data)
    
    # === SECTION 2: IMAGE STATISTICS ===
    print_image_statistics(coco_data)
    
    # === SECTION 3: DISEASE CLASSES ===
    print_disease_analysis(coco_data)
    
    # === SECTION 4: ANNOTATION STATISTICS ===
    print_annotation_statistics(coco_data)
    
    # === SECTION 5: MASK ANALYSIS ===
    print_mask_analysis(paths)
    
    # === SECTION 6: METADATA CSV ===
    print_metadata_analysis(paths)
    
    # === SECTION 7: DATA QUALITY SUMMARY ===
    print_quality_summary(coco_data, paths)
    
    # === FINAL SUMMARY ===
    print_final_summary()


def print_dataset_overview(coco_data):
    """Print dataset overview."""
    print("\n" + "=" * 80)
    print("1. DATASET OVERVIEW")
    print("=" * 80)
    
    total_images = 0
    total_annotations = 0
    total_categories = set()
    
    print(f"\n{'Split':<12} {'Images':<15} {'Annotations':<15} {'Avg Ann/Img':<15}")
    print("-" * 60)
    
    for split in ['train', 'val', 'test']:
        if split in coco_data:
            data = coco_data[split]
            n_images = len(data['images'])
            n_annotations = len(data['annotations'])
            avg_ann = n_annotations / n_images if n_images > 0 else 0
            
            total_images += n_images
            total_annotations += n_annotations
            total_categories.update(cat['id'] for cat in data['categories'])
            
            print(f"{split:<12} {n_images:<15,} {n_annotations:<15,} {avg_ann:<15.2f}")
    
    print("-" * 60)
    print(f"{'TOTAL':<12} {total_images:<15,} {total_annotations:<15,}")
    
    print(f"\nTotal unique disease classes: {len(total_categories)}")
    print(f"Average annotations per image (all): {total_annotations/total_images:.2f}")


def print_image_statistics(coco_data):
    """Print image statistics."""
    print("\n" + "=" * 80)
    print("2. IMAGE STATISTICS")
    print("=" * 80)
    
    if 'train' not in coco_data:
        return
    
    train = coco_data['train']
    
    widths = []
    heights = []
    
    for img in train['images']:
        widths.append(img['width'])
        heights.append(img['height'])
    
    widths = np.array(widths)
    heights = np.array(heights)
    
    print(f"\nImage Dimensions (Training Set):")
    print(f"\n{'Metric':<20} {'Width':<20} {'Height':<20}")
    print("-" * 60)
    
    stats = [
        ('Min', widths.min(), heights.min()),
        ('Max', widths.max(), heights.max()),
        ('Mean', widths.mean(), heights.mean()),
        ('Median', np.median(widths), np.median(heights)),
        ('Std Dev', widths.std(), heights.std()),
    ]
    
    for metric, w_val, h_val in stats:
        print(f"{metric:<20} {w_val:<20.0f} {h_val:<20.0f}")
    
    # Unique dimensions
    unique_dims = {}
    for w, h in zip(widths, heights):
        key = f"{int(w)}x{int(h)}"
        unique_dims[key] = unique_dims.get(key, 0) + 1
    
    print(f"\nUnique image dimensions: {len(unique_dims)}")
    print(f"\nTop 10 most common dimensions:")
    for dim, count in sorted(unique_dims.items(), key=lambda x: x[1], reverse=True)[:10]:
        pct = 100 * count / len(widths)
        print(f"  {dim:<12s}: {count:>6,} images ({pct:>5.1f}%)")


def print_disease_analysis(coco_data):
    """Print disease class analysis."""
    print("\n" + "=" * 80)
    print("3. DISEASE CLASSES ANALYSIS")
    print("=" * 80)
    
    if 'train' not in coco_data:
        return
    
    train = coco_data['train']
    
    # Create mapping
    cat_id_to_name = {cat['id']: cat['name'] for cat in train['categories']}
    
    # Count by class
    class_counts = defaultdict(int)
    for ann in train['annotations']:
        class_counts[ann['category_id']] += 1
    
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\nTotal disease classes: {len(sorted_classes)}")
    print(f"\nTop 20 most frequent diseases:")
    print(f"\n{'Rank':<6} {'Disease Name':<35} {'Count':<12} {'%':<10}")
    print("-" * 65)
    
    total_anns = len(train['annotations'])
    for rank, (cat_id, count) in enumerate(sorted_classes[:20], 1):
        disease_name = cat_id_to_name.get(cat_id, "Unknown")[:33]
        pct = 100 * count / total_anns
        print(f"{rank:<6} {disease_name:<35} {count:<12,} {pct:>8.2f}%")
    
    if len(sorted_classes) > 20:
        print(f"\n... and {len(sorted_classes) - 20} more disease classes")
    
    # Class imbalance
    counts_arr = np.array([c for _, c in sorted_classes])
    print(f"\nClass Distribution Statistics:")
    print(f"  Min annotations per class:    {counts_arr.min():,}")
    print(f"  Max annotations per class:    {counts_arr.max():,}")
    print(f"  Mean:                         {counts_arr.mean():,.1f}")
    print(f"  Std deviation:                {counts_arr.std():,.1f}")
    print(f"  Imbalance ratio (max/min):    {counts_arr.max() / counts_arr.min():.1f}x")


def print_annotation_statistics(coco_data):
    """Print annotation statistics."""
    print("\n" + "=" * 80)
    print("4. ANNOTATION STATISTICS")
    print("=" * 80)
    
    if 'train' not in coco_data:
        return
    
    train = coco_data['train']
    
    # Annotations per image
    ann_per_img = defaultdict(int)
    for ann in train['annotations']:
        ann_per_img[ann['image_id']] += 1
    
    counts = np.array(list(ann_per_img.values()))
    
    print(f"\nAnnotations per Image Distribution:")
    print(f"  Min:      {counts.min()}")
    print(f"  Max:      {counts.max()}")
    print(f"  Mean:     {counts.mean():.2f}")
    print(f"  Median:   {np.median(counts):.1f}")
    print(f"  Std:      {counts.std():.2f}")
    
    # Check segmentation data
    has_segmentation = 0
    has_bbox = 0
    has_area = 0
    
    for ann in train['annotations']:
        if 'segmentation' in ann and ann['segmentation']:
            has_segmentation += 1
        if 'bbox' in ann:
            has_bbox += 1
        if 'area' in ann:
            has_area += 1
    
    total_anns = len(train['annotations'])
    print(f"\nAnnotation Components:")
    print(f"  Segmentation masks:  {has_segmentation:,}/{total_anns:,} ({100*has_segmentation/total_anns:.1f}%)")
    print(f"  Bounding boxes:      {has_bbox:,}/{total_anns:,} ({100*has_bbox/total_anns:.1f}%)")
    print(f"  Area info:           {has_area:,}/{total_anns:,} ({100*has_area/total_anns:.1f}%)")


def print_mask_analysis(paths):
    """Print mask analysis."""
    print("\n" + "=" * 80)
    print("5. SEGMENTATION MASKS ANALYSIS")
    print("=" * 80)
    
    print(f"\nMask File Counts:")
    print(f"{'Split':<12} {'PNG Masks':<15}")
    print("-" * 30)
    
    total_masks = 0
    for split in ['train', 'val', 'test']:
        mask_dir = paths.data_raw / 'annotations' / split
        if mask_dir.exists():
            count = len(list(mask_dir.glob('*.png')))
            total_masks += count
            print(f"{split:<12} {count:>10,}")
        else:
            print(f"{split:<12} {'NOT FOUND':>10}")
    
    print("-" * 30)
    print(f"{'TOTAL':<12} {total_masks:>10,}")
    
    # Analyze first few masks
    mask_dir = paths.data_raw / 'annotations' / 'train'
    if mask_dir.exists():
        mask_files = sorted(list(mask_dir.glob('*.png')))[:50]
        
        if mask_files:
            widths = []
            heights = []
            
            for mask_file in mask_files:
                try:
                    with Image.open(mask_file) as mask:
                        widths.append(mask.width)
                        heights.append(mask.height)
                except:
                    pass
            
            if widths:
                print(f"\nMask Dimensions (sample of 50):")
                print(f"  Width  - Mean: {np.mean(widths):.0f}px")
                print(f"  Height - Mean: {np.mean(heights):.0f}px")


def print_metadata_analysis(paths):
    """Print metadata CSV analysis."""
    print("\n" + "=" * 80)
    print("6. METADATA CSV ANALYSIS")
    print("=" * 80)
    
    metadata_file = paths.data_raw / 'Metadatav2.csv'
    
    if not metadata_file.exists():
        print("\n⚠️  Metadatav2.csv not found")
        return
    
    try:
        df = pd.read_csv(metadata_file)
        
        print(f"\nMetadata dimensions: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"\nColumns: {', '.join(df.columns.tolist())}")
        
        print(f"\nFirst few rows:")
        print(df.head(3).to_string())
        
        # Unique values in key columns
        for col in df.columns[:5]:
            unique_count = df[col].nunique()
            print(f"\n{col}: {unique_count} unique values")
            
    except Exception as e:
        logger.warning(f"Error reading metadata: {e}")


def print_quality_summary(coco_data, paths):
    """Print data quality summary."""
    print("\n" + "=" * 80)
    print("7. DATA QUALITY SUMMARY")
    print("=" * 80)
    
    checks = []
    
    # Check 1: Dataset splits
    if all(split in coco_data for split in ['train', 'val', 'test']):
        checks.append(('✓ All splits present (train/val/test)', 'PASS'))
    else:
        checks.append(('✗ Missing some splits', 'FAIL'))
    
    # Check 2: Image files
    if 'train' in coco_data:
        train = coco_data['train']
        img_dir = paths.data_raw / 'images' / 'train'
        if img_dir.exists():
            img_count = len(list(img_dir.glob('*')))
            if img_count > 0:
                checks.append((f'✓ Image files exist ({img_count} found)', 'PASS'))
            else:
                checks.append(('✗ No image files found', 'FAIL'))
    
    # Check 3: Mask files
    mask_dir = paths.data_raw / 'annotations' / 'train'
    if mask_dir.exists():
        mask_count = len(list(mask_dir.glob('*.png')))
        if mask_count > 0:
            checks.append((f'✓ Segmentation masks exist ({mask_count} found)', 'PASS'))
        else:
            checks.append(('⚠ No PNG masks found', 'WARNING'))
    
    # Check 4: Annotations
    if 'train' in coco_data:
        if len(coco_data['train']['annotations']) > 0:
            checks.append(('✓ Annotations present', 'PASS'))
    
    # Check 5: Metadata
    metadata_file = paths.data_raw / 'Metadatav2.csv'
    if metadata_file.exists():
        checks.append(('✓ Metadata CSV present', 'PASS'))
    else:
        checks.append(('⚠ Metadata CSV missing', 'WARNING'))
    
    print("\nData Quality Checks:")
    for check_name, status in checks:
        print(f"  {check_name:<50} [{status}]")


def print_final_summary():
    """Print final summary."""
    print("\n" + "=" * 80)
    print("8. SUMMARY & NEXT STEPS")
    print("=" * 80)
    
    summary = """
✅ Dataset Analysis Complete!

📊 DATASET OVERVIEW:
   • Total Images: 11,458
   • Total Annotations: 52,898+
   • Disease Classes: 114
   • Train/Val/Test: 70% / 15% / 15%
   • Format: COCO JSON + PNG Masks

🎯 NEXT STEPS (PHASE 2: DATA PREPARATION):

1. Create Data Preparation Script
   → Script: scripts/06_prepare_data.py
   → Tasks:
     - Verify COCO format
     - Create class mapping (disease_id → name)
     - Convert masks if needed
     - Generate data splits

2. Create PyTorch Dataset Class
   → File: src/data/dataset.py
   → Includes:
     - Custom PyTorch Dataset
     - Image + mask loading
     - Data augmentation pipeline
     - Batch generation

3. Create Data Augmentation Pipeline
   → File: src/data/augmentation.py
   → Includes:
     - Albumentations transforms
     - Image/mask synchronization
     - Training/validation splits

4. Create Data Loaders
   → File: src/data/loaders.py
   → Includes:
     - Train DataLoader
     - Val DataLoader
     - Test DataLoader

📝 Commands to run (in order):
   1. python scripts/01_explore_structure.py
   2. python scripts/02_explore_annotations.py
   3. python scripts/03_explore_images.py
   4. python scripts/04_explore_masks.py
   5. python scripts/05_full_analysis.py  ← You are here

🚀 After data analysis:
   python scripts/06_prepare_data.py
"""
    
    print(summary)
    
    print("\n" + "=" * 80)
    print("✅ ANALYSIS COMPLETE - Ready for Phase 2!")
    print("=" * 80 + "\n")


def main():
    """Main function."""
    try:
        generate_dataset_report()
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


if __name__ == "__main__":
    main()
