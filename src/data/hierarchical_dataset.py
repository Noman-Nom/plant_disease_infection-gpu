"""
Hierarchical PyTorch Dataset for single plant.

Usage:
    from src.data.hierarchical_dataset import PlantDiseaseDataset
    
    dataset = PlantDiseaseDataset(
        plant='wheat',
        split='train',
        image_size=512,
        augment=True
    )
    
    image, mask, disease_id, disease_name = dataset[0]
"""
import pandas as pd
import torch
from pathlib import Path
from PIL import Image
import numpy as np
from torch.utils.data import Dataset


class PlantDiseaseDataset(Dataset):
    """Single-plant disease dataset with image + mask."""
    
    def __init__(
        self,
        plant: str,
        split: str = 'train',
        image_size: int = 512,
        augment: bool = False,
        project_root: Path = None,
    ):
        """
        Args:
            plant: Plant name (e.g., 'wheat', 'tomato')
            split: 'train', 'val', or 'test'
            image_size: Resize images to this size
            augment: Apply augmentation (train only)
            project_root: Project root path (auto-detected if None)
        """
        if project_root is None:
            project_root = Path(__file__).parent.parent.parent
        
        self.plant = plant.lower().replace(' ', '_')
        self.split = split
        self.image_size = image_size
        self.augment = augment and (split == 'train')  # Only augment train
        self.project_root = project_root
        
        # Load manifest
        manifest_path = (
            self.project_root / 'outputs' / 'manifests' / 
            f"{self.plant}_{split}.csv"
        )
        
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        
        self.df = pd.read_csv(manifest_path)
        
        # Build disease ID mapping (0-indexed for this plant)
        self.disease_ids = sorted(self.df['disease_id'].unique())
        self.disease_id_to_idx = {
            did: idx for idx, did in enumerate(self.disease_ids)
        }
        self.disease_idx_to_id = {idx: did for did, idx in self.disease_id_to_idx.items()}
        
        print(f"📦 Loaded {self.plant} {split} dataset:")
        print(f"   Images: {len(self.df)}")
        print(f"   Diseases: {len(self.disease_ids)} → {list(self.disease_ids)}")
        print(f"   Disease names: {self.df['disease_name'].unique().tolist()}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_path = self.project_root / row['image_path']
        image = Image.open(img_path).convert('RGB')
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        image_array = np.array(image, dtype=np.float32) / 255.0
        
        # Load mask
        mask_path = self.project_root / row['mask_path']
        mask = Image.open(mask_path).convert('L')
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        mask_array = np.array(mask, dtype=np.float32) / 255.0
        
        # Apply augmentation if needed
        if self.augment:
            image_array, mask_array = self._augment(image_array, mask_array)
        
        # Convert to tensors
        # Image: (C, H, W)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        # Mask: (1, H, W)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        
        # Disease info
        disease_id = int(row['disease_id'])
        disease_idx = self.disease_id_to_idx[disease_id]  # 0-indexed for this plant
        disease_name = row['disease_name']
        
        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'disease_id': disease_id,  # Global disease ID (from COCO)
            'disease_idx': torch.tensor(disease_idx, dtype=torch.long),  # Plant-specific index
            'disease_name': disease_name,
            'plant': self.plant,
        }
    
    def _augment(self, image, mask):
        """Simple augmentation: flips, rotations."""
        # Random horizontal flip
        if np.random.rand() > 0.5:
            image = np.fliplr(image)
            mask = np.fliplr(mask)
        
        # Random vertical flip
        if np.random.rand() > 0.5:
            image = np.flipud(image)
            mask = np.flipud(mask)
        
        # Random 90-degree rotation
        k = np.random.randint(0, 4)
        image = np.rot90(image, k)
        mask = np.rot90(mask, k)
        
        return image, mask
    
    def num_diseases(self):
        """Number of unique diseases for this plant."""
        return len(self.disease_ids)
    
    def get_class_weights(self):
        """Get class weights for imbalanced dataset (inverse frequency)."""
        counts = self.df['disease_idx'].map(
            lambda did: self.disease_id_to_idx[did]
        ).value_counts().sort_index()
        
        weights = torch.zeros(self.num_diseases())
        for idx, count in counts.items():
            weights[idx] = 1.0 / count
        
        # Normalize
        weights = weights / weights.sum() * self.num_diseases()
        return weights


# Simple test
if __name__ == '__main__':
    dataset = PlantDiseaseDataset(plant='wheat', split='train', augment=True)
    print(f"\nDataset size: {len(dataset)}")
    print(f"Num diseases: {dataset.num_diseases()}")
    
    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Image shape: {sample['image'].shape}")
    print(f"Mask shape: {sample['mask'].shape}")
    print(f"Disease: {sample['disease_name']} (idx={sample['disease_idx'].item()})")
