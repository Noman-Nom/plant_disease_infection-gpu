"""
STEP 1: Explore Dataset Directory Structure
============================================
This script explores the basic directory structure and files in the dataset.

Usage:
    python scripts/01_explore_structure.py
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import PathManager, get_logger

logger = get_logger(__name__)


def explore_directory_structure():
    """Explore the dataset directory structure."""
    print("\n" + "=" * 80)
    print("STEP 1: DATASET DIRECTORY STRUCTURE")
    print("=" * 80)
    
    paths = PathManager()
    data_raw = paths.data_raw
    
    logger.info(f"Dataset location: {data_raw}")
    
    if not data_raw.exists():
        logger.error(f"Dataset not found at {data_raw}")
        return False
    
    logger.info("✓ Dataset directory exists\n")
    
    # Tree view of directory structure
    print("\n📁 Directory Tree:")
    print(f"{data_raw}/")
    
    for root, dirs, files in os.walk(data_raw):
        level = root.replace(str(data_raw), '').count(os.sep)
        indent = "│   " * level
        print(f"{indent}├── {os.path.basename(root)}/")
        
        subindent = "│   " * (level + 1)
        
        # Sort and display files
        for file in sorted(files)[:10]:
            print(f"{subindent}├── {file}")
        
        if len(files) > 10:
            print(f"{subindent}├── ... and {len(files) - 10} more files")
    
    return True


def check_annotation_files():
    """Check if annotation JSON files exist."""
    print("\n" + "=" * 80)
    print("ANNOTATION FILES")
    print("=" * 80)
    
    paths = PathManager()
    data_raw = paths.data_raw
    
    annotations = {
        'train': data_raw / 'annotation_train.json',
        'val': data_raw / 'annotation_val.json',
        'test': data_raw / 'annotation_test.json'
    }
    
    for split, filepath in annotations.items():
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            logger.info(f"✓ annotation_{split}.json exists ({size_mb:.2f} MB)")
        else:
            logger.warning(f"✗ annotation_{split}.json NOT FOUND")
    
    return True


def count_images_and_masks():
    """Count images and masks in each split."""
    print("\n" + "=" * 80)
    print("IMAGE & MASK COUNTS")
    print("=" * 80)
    
    paths = PathManager()
    data_raw = paths.data_raw
    
    splits = ['train', 'val', 'test']
    total_images = 0
    total_masks = 0
    
    print("\n📷 IMAGES:")
    for split in splits:
        img_dir = data_raw / 'images' / split
        if img_dir.exists():
            count = len(list(img_dir.glob('*')))
            total_images += count
            print(f"  {split:10s}: {count:6d} images")
        else:
            print(f"  {split:10s}: NOT FOUND")
    print(f"  {'TOTAL':10s}: {total_images:6d} images")
    
    print("\n🎨 SEGMENTATION MASKS:")
    for split in splits:
        mask_dir = data_raw / 'annotations' / split
        if mask_dir.exists():
            count = len(list(mask_dir.glob('*.png')))
            total_masks += count
            print(f"  {split:10s}: {count:6d} masks (PNG)")
        else:
            print(f"  {split:10s}: NOT FOUND")
    print(f"  {'TOTAL':10s}: {total_masks:6d} masks")
    
    return True


def check_metadata():
    """Check metadata CSV file."""
    print("\n" + "=" * 80)
    print("METADATA FILE")
    print("=" * 80)
    
    paths = PathManager()
    data_raw = paths.data_raw
    
    metadata_file = data_raw / 'Metadatav2.csv'
    if metadata_file.exists():
        size_kb = metadata_file.stat().st_size / 1024
        logger.info(f"✓ Metadatav2.csv exists ({size_kb:.2f} KB)")
        return True
    else:
        logger.warning("✗ Metadatav2.csv NOT FOUND")
        return False


def main():
    """Main function."""
    print("\n" + "╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "PlantSegV3 Dataset Explorer - Step 1: Directory Structure".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")
    
    try:
        # Run checks
        success = True
        success = explore_directory_structure() and success
        success = check_annotation_files() and success
        success = count_images_and_masks() and success
        success = check_metadata() and success
        
        if success:
            print("\n" + "=" * 80)
            print("✅ STEP 1 COMPLETE: Dataset structure verified!")
            print("=" * 80)
            print("\n📝 Next step: Run 'python scripts/02_explore_annotations.py'")
            print("=" * 80 + "\n")
        else:
            print("\n⚠️  Some files were not found. Please check dataset path.")
            
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)


if __name__ == "__main__":
    main()
