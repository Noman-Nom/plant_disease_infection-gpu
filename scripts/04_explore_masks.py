"""
STEP 4: Explore Segmentation Masks
==================================
This script analyzes PNG segmentation masks in the dataset.

Usage:
    python scripts/04_explore_masks.py
"""

import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import PathManager, get_logger

logger = get_logger(__name__)


def load_coco_train():
    """Load training COCO data."""
    paths = PathManager()
    ann_file = paths.data_raw / 'annotation_train.json'
    
    with open(ann_file, 'r') as f:
        return json.load(f)


def check_mask_files():
    """Check PNG mask files."""
    print("\n" + "=" * 80)
    print("STEP 4: SEGMENTATION MASKS ANALYSIS")
    print("=" * 80)
    
    paths = PathManager()
    
    masks_found = {}
    total_mask_files = 0
    total_mask_size_mb = 0
    
    for split in ['train', 'val', 'test']:
        mask_dir = paths.data_raw / 'annotations' / split
        
        if not mask_dir.exists():
            logger.warning(f"⚠️  Mask directory not found: {mask_dir}")
            masks_found[split] = 0
            continue
        
        mask_files = list(mask_dir.glob('*.png'))
        masks_found[split] = len(mask_files)
        total_mask_files += len(mask_files)
        
        # Calculate total size
        split_size = sum(f.stat().st_size for f in mask_files) / (1024 * 1024)
        total_mask_size_mb += split_size
        
        logger.info(f"✓ Found {len(mask_files):,} PNG masks in {split}")
    
    print(f"\n📊 MASK FILE STATISTICS:")
    print(f"  Train:  {masks_found.get('train', 0):,} masks")
    print(f"  Val:    {masks_found.get('val', 0):,} masks")
    print(f"  Test:   {masks_found.get('test', 0):,} masks")
    print(f"  TOTAL:  {total_mask_files:,} masks")
    print(f"  Size:   {total_mask_size_mb:.1f} MB")
    
    return masks_found


def analyze_mask_properties():
    """Analyze properties of mask files."""
    print("\n" + "=" * 80)
    print("MASK PROPERTIES ANALYSIS")
    print("=" * 80)
    
    paths = PathManager()
    mask_dir = paths.data_raw / 'annotations' / 'train'
    
    if not mask_dir.exists():
        logger.warning("No training masks found")
        return
    
    mask_files = sorted(list(mask_dir.glob('*.png')))
    
    if not mask_files:
        logger.warning("No PNG mask files found")
        return
    
    print(f"\nAnalyzing first 100 masks...")
    
    widths = []
    heights = []
    unique_values = []
    dtypes = []
    
    for idx, mask_file in enumerate(mask_files[:100]):
        try:
            mask = Image.open(mask_file)
            widths.append(mask.width)
            heights.append(mask.height)
            dtypes.append(mask.mode)
            
            # Get unique pixel values (for small masks)
            mask_array = np.array(mask)
            unique_values.append(len(np.unique(mask_array)))
            
        except Exception as e:
            logger.warning(f"Could not read {mask_file.name}: {e}")
    
    if not widths:
        logger.error("No masks could be read")
        return
    
    widths = np.array(widths)
    heights = np.array(heights)
    unique_values = np.array(unique_values)
    
    print(f"\n📐 MASK DIMENSIONS:")
    print(f"  Width  - Min: {widths.min()}, Max: {widths.max()}, Mean: {widths.mean():.0f}")
    print(f"  Height - Min: {heights.min()}, Max: {heights.max()}, Mean: {heights.mean():.0f}")
    
    print(f"\n🎨 PIXEL DATA TYPES:")
    dtype_counts = {}
    for dtype in dtypes:
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
    
    for dtype, count in sorted(dtype_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {dtype:10s}: {count} masks")
    
    print(f"\n📊 UNIQUE VALUES PER MASK (first 100):")
    print(f"  Min:     {unique_values.min()}")
    print(f"  Max:     {unique_values.max()}")
    print(f"  Mean:    {unique_values.mean():.1f}")
    print(f"  Median:  {np.median(unique_values):.1f}")


def analyze_mask_values(coco_data):
    """Analyze pixel values in masks."""
    print("\n" + "=" * 80)
    print("MASK PIXEL VALUE ANALYSIS")
    print("=" * 80)
    
    paths = PathManager()
    mask_dir = paths.data_raw / 'annotations' / 'train'
    
    if not mask_dir.exists():
        logger.warning("No training masks found")
        return
    
    mask_files = sorted(list(mask_dir.glob('*.png')))
    
    print(f"\nSampling pixel values from 50 masks...")
    
    all_values = set()
    pixel_counts = {}
    
    for idx, mask_file in enumerate(mask_files[:50]):
        try:
            mask = Image.open(mask_file)
            mask_array = np.array(mask)
            
            unique_vals = np.unique(mask_array)
            all_values.update(unique_vals)
            
            for val in unique_vals:
                pixel_counts[int(val)] = pixel_counts.get(int(val), 0) + np.sum(mask_array == val)
                
        except Exception as e:
            pass
    
    print(f"\n📊 PIXEL VALUE STATISTICS (50 masks):")
    print(f"  Unique values: {len(all_values)}")
    print(f"  Value range: {min(all_values)} to {max(all_values)}")
    
    # Most common values
    top_values = sorted(pixel_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\n  Top 10 pixel values (by frequency):")
    for val, count in top_values:
        print(f"    Value {val:3d}: {count:,} pixels")


def sample_mask_files():
    """Show information about sample mask files."""
    print("\n" + "=" * 80)
    print("SAMPLE MASK FILES")
    print("=" * 80)
    
    paths = PathManager()
    mask_dir = paths.data_raw / 'annotations' / 'train'
    
    if not mask_dir.exists():
        logger.warning("No training masks found")
        return
    
    mask_files = sorted(list(mask_dir.glob('*.png')))[:5]
    
    print(f"\nFirst 5 mask files:")
    print(f"{'File Name':<40} {'Size':<15} {'Dimensions':<15}")
    print("-" * 70)
    
    for mask_file in mask_files:
        size_kb = mask_file.stat().st_size / 1024
        try:
            mask = Image.open(mask_file)
            dims = f"{mask.width}x{mask.height}"
            print(f"{mask_file.name:<40} {size_kb:>6.2f} KB        {dims:<15}")
        except Exception as e:
            print(f"{mask_file.name:<40} {size_kb:>6.2f} KB        ERROR")


def main():
    """Main function."""
    print("\n" + "╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "PlantSegV3 Dataset Explorer - Step 4: Segmentation Masks".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")
    
    try:
        # Check masks
        masks_found = check_mask_files()
        
        if not any(masks_found.values()):
            logger.error("No mask files found in the dataset!")
            return
        
        # Load COCO for reference
        logger.info("Loading training data...")
        coco_data = load_coco_train()
        
        # Analyze
        analyze_mask_properties()
        analyze_mask_values(coco_data)
        sample_mask_files()
        
        print("\n" + "=" * 80)
        print("✅ STEP 4 COMPLETE: Masks analyzed!")
        print("=" * 80)
        print("\n📝 Next step: Run 'python scripts/05_full_analysis.py' for complete report")
        print("=" * 80 + "\n")
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


if __name__ == "__main__":
    main()
