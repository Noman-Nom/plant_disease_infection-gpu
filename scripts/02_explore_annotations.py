"""
STEP 2: Explore COCO Annotations Format
========================================
This script loads and analyzes the COCO JSON annotation files.

Usage:
    python scripts/02_explore_annotations.py
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import PathManager, get_logger

logger = get_logger(__name__)


def load_coco_annotations():
    """Load COCO annotations for all splits."""
    print("\n" + "=" * 80)
    print("STEP 2: COCO ANNOTATIONS FORMAT")
    print("=" * 80)
    
    paths = PathManager()
    data_raw = paths.data_raw
    
    coco_data = {}
    
    for split in ['train', 'val', 'test']:
        ann_file = data_raw / f'annotation_{split}.json'
        
        if not ann_file.exists():
            logger.warning(f"⚠️  {ann_file.name} not found")
            continue
        
        logger.info(f"Loading {split} annotations...")
        with open(ann_file, 'r') as f:
            coco_data[split] = json.load(f)
        logger.info(f"✓ Loaded {split} annotations")
    
    return coco_data


def analyze_coco_structure(coco_data):
    """Analyze the structure of COCO data."""
    print("\n" + "=" * 80)
    print("COCO DATA STRUCTURE")
    print("=" * 80)
    
    if 'train' not in coco_data:
        logger.error("No training data available")
        return
    
    train = coco_data['train']
    
    # Top-level keys
    print("\n🔑 COCO JSON Top-Level Keys:")
    for key in train.keys():
        print(f"   - {key}")
    
    # Info section
    if 'info' in train:
        print("\n📋 INFO Section:")
        for key, value in train['info'].items():
            print(f"   - {key}: {value}")
    
    # Sample image
    print("\n📷 SAMPLE IMAGE Structure:")
    if train['images']:
        sample_image = train['images'][0]
        for key, value in sample_image.items():
            if isinstance(value, str) and len(str(value)) > 50:
                print(f"   - {key}: {str(value)[:50]}...")
            else:
                print(f"   - {key}: {value}")
    
    # Sample annotation
    print("\n📝 SAMPLE ANNOTATION Structure:")
    if train['annotations']:
        sample_ann = train['annotations'][0]
        for key, value in sample_ann.items():
            if key == 'segmentation':
                if isinstance(value, list) and len(value) > 0:
                    print(f"   - {key}: [RLE or polygon array] - {len(value)} elements")
                else:
                    print(f"   - {key}: {value}")
            elif isinstance(value, str) and len(str(value)) > 50:
                print(f"   - {key}: {str(value)[:50]}...")
            else:
                print(f"   - {key}: {value}")
    
    # Sample category
    print("\n🏷️  SAMPLE CATEGORY Structure:")
    if train['categories']:
        sample_cat = train['categories'][0]
        for key, value in sample_cat.items():
            print(f"   - {key}: {value}")


def print_dataset_statistics(coco_data):
    """Print statistics for each split."""
    print("\n" + "=" * 80)
    print("DATASET STATISTICS")
    print("=" * 80)
    
    total_images = 0
    total_annotations = 0
    total_categories = 0
    
    for split in ['train', 'val', 'test']:
        if split not in coco_data:
            continue
        
        data = coco_data[split]
        n_images = len(data['images'])
        n_annotations = len(data['annotations'])
        n_categories = len(data['categories'])
        
        total_images += n_images
        total_annotations += n_annotations
        
        if split == 'train':
            total_categories = n_categories
        
        print(f"\n{split.upper()}:")
        print(f"  Images:       {n_images:,}")
        print(f"  Annotations:  {n_annotations:,}")
        print(f"  Categories:   {n_categories}")
        print(f"  Avg ann/img:  {n_annotations/n_images:.2f}")
    
    print(f"\nTOTAL:")
    print(f"  Images:       {total_images:,}")
    print(f"  Annotations:  {total_annotations:,}")
    print(f"  Categories:   {total_categories}")


def analyze_categories(coco_data):
    """Analyze disease categories."""
    print("\n" + "=" * 80)
    print("DISEASE CATEGORIES")
    print("=" * 80)
    
    if 'train' not in coco_data:
        return
    
    train = coco_data['train']
    
    # Create category ID to name mapping
    cat_id_to_name = {cat['id']: cat['name'] for cat in train['categories']}
    
    # Count annotations per category
    class_counts = defaultdict(int)
    for ann in train['annotations']:
        cat_id = ann['category_id']
        class_counts[cat_id] += 1
    
    # Sort by count
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\nTotal disease classes: {len(sorted_classes)}")
    
    print("\n🏆 TOP 15 Most Frequent Diseases:")
    print(f"{'Rank':<6} {'Disease Name':<35} {'Count':<10} {'%':<8}")
    print("-" * 60)
    
    total_annotations = len(train['annotations'])
    for rank, (cat_id, count) in enumerate(sorted_classes[:15], 1):
        disease_name = cat_id_to_name.get(cat_id, "Unknown")[:33]
        percentage = (count / total_annotations) * 100
        print(f"{rank:<6} {disease_name:<35} {count:<10,} {percentage:>6.2f}%")
    
    if len(sorted_classes) > 15:
        print(f"\n... and {len(sorted_classes) - 15} more categories")
    
    # Statistics
    import numpy as np
    counts_array = np.array([count for _, count in sorted_classes])
    
    print(f"\n📊 Category Distribution Statistics:")
    print(f"  Min:    {counts_array.min():,} annotations")
    print(f"  Max:    {counts_array.max():,} annotations")
    print(f"  Mean:   {counts_array.mean():,.1f} annotations")
    print(f"  Median: {np.median(counts_array):,.1f} annotations")
    print(f"  Std:    {counts_array.std():,.1f}")


def check_segmentation_format(coco_data):
    """Check segmentation format in annotations."""
    print("\n" + "=" * 80)
    print("SEGMENTATION FORMAT")
    print("=" * 80)
    
    if 'train' not in coco_data:
        return
    
    train = coco_data['train']
    
    # Sample annotations with segmentation
    seg_types = defaultdict(int)
    has_bbox = 0
    has_area = 0
    has_iscrowd = 0
    
    for ann in train['annotations'][:1000]:  # Check first 1000
        if 'segmentation' in ann and ann['segmentation']:
            seg_type = type(ann['segmentation']).__name__
            if isinstance(ann['segmentation'], list):
                if len(ann['segmentation']) > 0:
                    if isinstance(ann['segmentation'][0], dict):
                        seg_type = "RLE (Run Length Encoding)"
                    elif isinstance(ann['segmentation'][0], (list, float)):
                        seg_type = "Polygon coordinates"
            seg_types[seg_type] += 1
        
        if 'bbox' in ann:
            has_bbox += 1
        if 'area' in ann:
            has_area += 1
        if 'iscrowd' in ann:
            has_iscrowd += 1
    
    print(f"\nSegmentation Types (first 1000 annotations):")
    for seg_type, count in seg_types.items():
        print(f"  - {seg_type}: {count} annotations")
    
    total_checked = min(1000, len(train['annotations']))
    print(f"\nBounding Boxes:  {has_bbox}/{total_checked} ({100*has_bbox/total_checked:.1f}%)")
    print(f"Area info:       {has_area}/{total_checked} ({100*has_area/total_checked:.1f}%)")
    print(f"IsCrowd flag:    {has_iscrowd}/{total_checked} ({100*has_iscrowd/total_checked:.1f}%)")


def main():
    """Main function."""
    print("\n" + "╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "PlantSegV3 Dataset Explorer - Step 2: COCO Annotations".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")
    
    try:
        # Load data
        coco_data = load_coco_annotations()
        
        if not coco_data:
            logger.error("No annotation data loaded")
            return
        
        # Analyze
        analyze_coco_structure(coco_data)
        print_dataset_statistics(coco_data)
        analyze_categories(coco_data)
        check_segmentation_format(coco_data)
        
        print("\n" + "=" * 80)
        print("✅ STEP 2 COMPLETE: Annotations analyzed!")
        print("=" * 80)
        print("\n📝 Next step: Run 'python scripts/03_explore_images.py'")
        print("=" * 80 + "\n")
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


if __name__ == "__main__":
    main()
