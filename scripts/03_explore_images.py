"""
STEP 3: Explore Images & Statistics
===================================
This script loads and analyzes images in the dataset.

Usage:
    python scripts/03_explore_images.py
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


def analyze_image_properties(coco_data):
    """Analyze image dimensions and properties."""
    print("\n" + "=" * 80)
    print("STEP 3: IMAGE STATISTICS & PROPERTIES")
    print("=" * 80)
    
    paths = PathManager()
    
    widths = []
    heights = []
    aspect_ratios = []
    image_sizes_mb = []
    
    print("\nAnalyzing image properties...")
    
    for idx, img_info in enumerate(coco_data['images']):
        if idx % 2000 == 0 and idx > 0:
            logger.info(f"  Processed {idx}/{len(coco_data['images'])} images...")
        
        widths.append(img_info['width'])
        heights.append(img_info['height'])
        aspect_ratios.append(img_info['width'] / img_info['height'])
        
        # Try to get actual file size
        img_path = paths.data_raw / 'images' / 'train' / img_info['file_name']
        if img_path.exists():
            image_sizes_mb.append(img_path.stat().st_size / (1024 * 1024))
    
    widths = np.array(widths)
    heights = np.array(heights)
    aspect_ratios = np.array(aspect_ratios)
    image_sizes_mb = np.array(image_sizes_mb)
    
    # Print statistics
    print("\n" + "=" * 80)
    print("IMAGE DIMENSIONS (pixels)")
    print("=" * 80)
    
    print(f"\nWIDTH:")
    print(f"  Min:     {widths.min():,}")
    print(f"  Max:     {widths.max():,}")
    print(f"  Mean:    {widths.mean():,.1f}")
    print(f"  Median:  {np.median(widths):,.1f}")
    print(f"  Std:     {widths.std():,.1f}")
    
    print(f"\nHEIGHT:")
    print(f"  Min:     {heights.min():,}")
    print(f"  Max:     {heights.max():,}")
    print(f"  Mean:    {heights.mean():,.1f}")
    print(f"  Median:  {np.median(heights):,.1f}")
    print(f"  Std:     {heights.std():,.1f}")
    
    print(f"\nASPECT RATIO (W/H):")
    print(f"  Min:     {aspect_ratios.min():.2f}")
    print(f"  Max:     {aspect_ratios.max():.2f}")
    print(f"  Mean:    {aspect_ratios.mean():.2f}")
    print(f"  Median:  {np.median(aspect_ratios):.2f}")
    print(f"  Std:     {aspect_ratios.std():.2f}")
    
    if len(image_sizes_mb) > 0:
        print(f"\nFILE SIZES:")
        print(f"  Min:     {image_sizes_mb.min():.2f} MB")
        print(f"  Max:     {image_sizes_mb.max():.2f} MB")
        print(f"  Mean:    {image_sizes_mb.mean():.2f} MB")
        print(f"  Total:   {image_sizes_mb.sum():.1f} MB")
    
    # Count unique dimensions
    unique_dims = {}
    for w, h in zip(widths, heights):
        key = f"{int(w)}x{int(h)}"
        unique_dims[key] = unique_dims.get(key, 0) + 1
    
    print(f"\nUNIQUE IMAGE DIMENSIONS:")
    print(f"  Total: {len(unique_dims)} different sizes")
    
    top_dims = sorted(unique_dims.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"  Top 10:")
    for dim, count in top_dims:
        print(f"    - {dim}: {count:,} images")


def check_image_files(coco_data):
    """Check if image files exist and are readable."""
    print("\n" + "=" * 80)
    print("IMAGE FILE VALIDATION")
    print("=" * 80)
    
    paths = PathManager()
    
    # Check existence
    missing_count = 0
    unreadable_count = 0
    channel_count = {}
    
    print("\nValidating image files...")
    
    for idx, img_info in enumerate(coco_data['images']):
        if idx % 2000 == 0 and idx > 0:
            logger.info(f"  Checked {idx}/{len(coco_data['images'])} images...")
        
        img_path = paths.data_raw / 'images' / 'train' / img_info['file_name']
        
        if not img_path.exists():
            missing_count += 1
            continue
        
        # Try to open
        try:
            with Image.open(img_path) as img:
                channels = len(img.getbands())
                mode = img.mode
                channel_count[mode] = channel_count.get(mode, 0) + 1
        except Exception as e:
            unreadable_count += 1
    
    total = len(coco_data['images'])
    existing = total - missing_count
    
    print(f"\n📁 FILE EXISTENCE:")
    print(f"  Total images in metadata:  {total:,}")
    print(f"  Files found:               {existing:,} ({100*existing/total:.1f}%)")
    print(f"  Missing files:             {missing_count:,} ({100*missing_count/total:.1f}%)")
    
    if existing > 0:
        readable = existing - unreadable_count
        print(f"\n📖 FILE READABILITY:")
        print(f"  Files readable:            {readable:,} ({100*readable/existing:.1f}%)")
        print(f"  Files unreadable:          {unreadable_count:,}")
        
        print(f"\n🎨 IMAGE FORMATS:")
        for mode, count in sorted(channel_count.items(), key=lambda x: x[1], reverse=True):
            print(f"  {mode:10s}: {count:,} images")


def analyze_annotations_per_image(coco_data):
    """Analyze how many annotations each image has."""
    print("\n" + "=" * 80)
    print("ANNOTATIONS PER IMAGE")
    print("=" * 80)
    
    # Count annotations per image
    ann_per_image = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        ann_per_image[img_id] = ann_per_image.get(img_id, 0) + 1
    
    counts = np.array(list(ann_per_image.values()))
    
    print(f"\nAnnotations per image statistics:")
    print(f"  Min:     {counts.min()}")
    print(f"  Max:     {counts.max()}")
    print(f"  Mean:    {counts.mean():.2f}")
    print(f"  Median:  {np.median(counts):.1f}")
    print(f"  Std:     {counts.std():.2f}")
    
    # Distribution
    distribution = {}
    for count in counts:
        key = f"{int(count)} annotations"
        distribution[key] = distribution.get(key, 0) + 1
    
    print(f"\nAnnotations distribution (images with N annotations):")
    for ann_count in sorted(set(counts)):
        num_images = np.sum(counts == ann_count)
        pct = 100 * num_images / len(counts)
        bar_width = int(pct / 2)
        bar = "█" * bar_width
        print(f"  {ann_count:3d} annotations: {num_images:6,} images ({pct:5.1f}%) {bar}")


def main():
    """Main function."""
    print("\n" + "╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "PlantSegV3 Dataset Explorer - Step 3: Images Analysis".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")
    
    try:
        # Load data
        logger.info("Loading training data...")
        coco_data = load_coco_train()
        logger.info(f"✓ Loaded {len(coco_data['images'])} training images")
        
        # Analyze
        analyze_image_properties(coco_data)
        check_image_files(coco_data)
        analyze_annotations_per_image(coco_data)
        
        print("\n" + "=" * 80)
        print("✅ STEP 3 COMPLETE: Images analyzed!")
        print("=" * 80)
        print("\n📝 Next step: Run 'python scripts/04_explore_masks.py'")
        print("=" * 80 + "\n")
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


if __name__ == "__main__":
    main()
