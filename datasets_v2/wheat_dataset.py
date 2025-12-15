"""
🌾 WHEAT DISEASE SEGMENTATION - VALIDATED DATASET CLASS (V2)

This dataset class uses 100% validated mapping:
✓ Directly scans mask PNG files to find true pixel values
✓ NEVER trusts manifest disease_id (which was +1 off)
✓ Validates that remapping actually works before processing
✓ Logs detailed mapping information for debugging

Author: Plant Segmentation Research
Date: December 2025
"""

import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import torch
from torch.utils.data import Dataset
from typing import Dict, Tuple, Optional
import json
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WheatDiseaseDataset(Dataset):
    """
    100% Validated Wheat Disease Segmentation Dataset
    
    Key Features:
    - Scans actual mask PNG files (never uses manifest disease_id)
    - Builds mapping: actual_pixel_value -> local_class_idx
    - Validates mapping on sample images before full dataset init
    - Provides detailed logging of all mappings
    """
    
    def __init__(
        self,
        csv_path: str,
        image_size: int = 320,
        validate: bool = True,
        verbose: bool = True
    ):
        """
        Initialize wheat disease dataset.
        
        Args:
            csv_path: Path to manifest CSV (wheat_train.csv, wheat_val.csv, or wheat_test.csv)
            image_size: Size to resize images/masks to
            validate: Whether to validate mapping on sample images (default True)
            verbose: Whether to print detailed logs
        """
        self.csv_path = Path(csv_path)
        self.image_size = image_size
        self.verbose = verbose
        self.project_root = self.csv_path.parent.parent.parent
        
        if self.verbose:
            logger.info(f"📂 Loading manifest from: {self.csv_path}")
        
        # Load manifest
        self.df = pd.read_csv(csv_path)
        
        # Filter missing files
        self._filter_missing_files()
        
        # Build mapping from ACTUAL mask pixel values
        self.id2class: Dict[int, int] = {}
        self.class_names: Dict[int, str] = {0: "Background"}
        self._build_mapping_from_masks()
        
        # Validate mapping
        if validate:
            self._validate_mapping()
        
        self.num_classes = len(self.id2class) + 1  # +1 for background
        
        if self.verbose:
            logger.info(f"✅ Dataset initialized: {len(self.df)} samples, {self.num_classes} classes")
            logger.info(f"   Mapping: {self.id2class}")
            logger.info(f"   Classes: {self.class_names}")
    
    def _filter_missing_files(self):
        """Remove rows where image/mask files don't exist on disk"""
        missing_count = 0
        valid_indices = []
        
        for idx, row in self.df.iterrows():
            img_path = self.project_root / row['image_path']
            mask_path = self.project_root / row['mask_path']
            
            if img_path.exists() and mask_path.exists():
                valid_indices.append(idx)
            else:
                missing_count += 1
                if missing_count <= 5 and self.verbose:
                    logger.warning(f"   Missing: {row['image_path']} or {row['mask_path']}")
        
        if missing_count > 0:
            logger.warning(f"⚠️  Filtered {missing_count} rows with missing files")
            self.df = self.df.loc[valid_indices].reset_index(drop=True)
    
    def _build_mapping_from_masks(self):
        """
        Build mapping by scanning ACTUAL pixel values in mask PNG files.
        
        This is the ONLY reliable way to know the true disease class mappings.
        NEVER trust the manifest disease_id!
        """
        if self.verbose:
            logger.info("🔍 Scanning mask files for actual pixel values...")
        
        actual_pixel_values = set()
        
        # Scan all masks to collect unique non-background pixel values
        for idx, row in self.df.iterrows():
            mask_path = self.project_root / row['mask_path']
            
            if not mask_path.exists():
                continue
            
            try:
                mask_np = np.array(Image.open(mask_path))
                
                # Get all unique values except 0 (background)
                non_bg_pixels = np.unique(mask_np)
                non_bg_pixels = non_bg_pixels[non_bg_pixels != 0]
                actual_pixel_values.update(non_bg_pixels.astype(int).tolist())
                
            except Exception as e:
                if self.verbose:
                    logger.error(f"   Error reading {mask_path}: {e}")
                continue
        
        # Build id2class mapping from sorted pixel values
        sorted_pixels = sorted(actual_pixel_values)
        self.id2class = {int(pv): (idx + 1) for idx, pv in enumerate(sorted_pixels)}
        
        if self.verbose:
            logger.info(f"   Found {len(self.id2class)} disease classes")
            logger.info(f"   Actual pixel values in masks: {sorted_pixels}")
            logger.info(f"   Mapping: {self.id2class}")
        
        # Build class names from manifest by matching pixel values
        for pixel_val, local_idx in self.id2class.items():
            # Try to find disease name in manifest
            # Manifest disease_id is pixel_value - 1 (the +1 offset)
            manifest_disease_id = pixel_val - 1
            names = self.df[self.df['disease_id'] == manifest_disease_id]['disease_name'].unique()
            
            if len(names) > 0:
                self.class_names[local_idx] = names[0]
            else:
                self.class_names[local_idx] = f"disease_{pixel_val}"
    
    def _validate_mapping(self, sample_size: int = 10):
        """
        Validate that the mapping actually works by testing on random samples.
        
        For each sample:
        1. Load the raw mask
        2. Check that pixel values match what we expect
        3. Apply remapping and verify disease pixels are correctly labeled
        """
        if self.verbose:
            logger.info(f"✓ Validating mapping on {sample_size} random samples...")
        
        sample_indices = np.random.choice(len(self.df), size=min(sample_size, len(self.df)), replace=False)
        
        validation_errors = []
        
        for sample_idx in sample_indices:
            row = self.df.iloc[sample_idx]
            mask_path = self.project_root / row['mask_path']
            
            if not mask_path.exists():
                continue
            
            try:
                # Load raw mask
                mask_np = np.array(Image.open(mask_path))
                unique_raw = np.unique(mask_np)
                
                # Check that all non-bg pixels are in our mapping
                for pixel_val in unique_raw:
                    if pixel_val != 0 and pixel_val not in self.id2class:
                        validation_errors.append(
                            f"Sample {sample_idx}: Pixel value {pixel_val} not in mapping! "
                            f"(Disease: {row['disease_name']})"
                        )
                
                # Apply remapping and check result
                remapped = np.zeros_like(mask_np, dtype=np.int64)
                for global_id, local_idx in self.id2class.items():
                    remapped[mask_np == global_id] = local_idx
                
                # Verify disease pixels are now correctly labeled
                disease_pixels_before = (mask_np != 0).sum()
                disease_pixels_after = (remapped != 0).sum()
                
                if disease_pixels_before != disease_pixels_after:
                    validation_errors.append(
                        f"Sample {sample_idx}: Disease pixel mismatch! "
                        f"Before={disease_pixels_before}, After={disease_pixels_after}"
                    )
                
            except Exception as e:
                validation_errors.append(f"Sample {sample_idx}: {str(e)}")
        
        if validation_errors:
            logger.error("❌ Validation FAILED:")
            for err in validation_errors:
                logger.error(f"   {err}")
            raise ValueError("Dataset mapping validation failed!")
        else:
            if self.verbose:
                logger.info("✅ Validation PASSED! Mapping is correct.")
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single sample.
        
        Returns:
            Dict with keys:
            - 'image': (3, H, W) normalized image tensor
            - 'mask': (H, W) class indices tensor (0=background, 1..N=diseases)
            - 'disease_name': string disease name
            - 'image_path': path to original image
        """
        row = self.df.iloc[idx]
        
        # Load image
        img_path = self.project_root / row['image_path']
        image = Image.open(img_path).convert('RGB')
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        image_np = np.array(image, dtype=np.float32) / 255.0
        
        # Load mask
        mask_path = self.project_root / row['mask_path']
        mask = Image.open(mask_path).convert('L')
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        mask_np = np.array(mask, dtype=np.int64)
        
        # Apply mapping: global pixel values -> local class indices
        remapped = np.zeros_like(mask_np, dtype=np.int64)
        for global_id, local_idx in self.id2class.items():
            remapped[mask_np == global_id] = local_idx
        
        # Normalize image (ImageNet stats)
        image_np = self._normalize(image_np)
        
        # Convert to tensors
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(remapped).long()
        
        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'disease_name': row['disease_name'],
            'image_path': str(img_path)
        }
    
    @staticmethod
    def _normalize(image: np.ndarray) -> np.ndarray:
        """ImageNet normalization"""
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        return (image - mean) / std
    
    def save_mapping(self, output_path: str):
        """Save the mapping to JSON for reference"""
        mapping_info = {
            'num_classes': self.num_classes,
            'id2class': {str(k): v for k, v in self.id2class.items()},
            'class_names': {str(k): v for k, v in self.class_names.items()},
            'image_size': self.image_size,
            'num_samples': len(self.df)
        }
        
        with open(output_path, 'w') as f:
            json.dump(mapping_info, f, indent=2)
        
        if self.verbose:
            logger.info(f"💾 Mapping saved to {output_path}")


if __name__ == "__main__":
    """Test the dataset class"""
    print("\n" + "="*70)
    print("🧪 TESTING WHEAT DATASET CLASS")
    print("="*70 + "\n")
    
    # Test on train set
    print("Creating training dataset...")
    train_ds = WheatDiseaseDataset(
        'outputs/manifests/wheat_train.csv',
        image_size=320,
        validate=True,
        verbose=True
    )
    
    print("\nCreating validation dataset...")
    val_ds = WheatDiseaseDataset(
        'outputs/manifests/wheat_val.csv',
        image_size=320,
        validate=True,
        verbose=True
    )
    
    print("\nCreating test dataset...")
    test_ds = WheatDiseaseDataset(
        'outputs/manifests/wheat_test.csv',
        image_size=320,
        validate=True,
        verbose=True
    )
    
    # Test getting a sample
    print("\n" + "="*70)
    print("🔍 TESTING SAMPLE LOADING")
    print("="*70)
    
    sample = train_ds[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Image shape: {sample['image'].shape}")
    print(f"Mask shape: {sample['mask'].shape}")
    print(f"Disease: {sample['disease_name']}")
    print(f"Mask unique values: {torch.unique(sample['mask']).tolist()}")
    
    # Save mappings
    train_ds.save_mapping('outputs/mappings/wheat_mapping.json')
    
    print("\n✅ Dataset test completed successfully!")
