"""
Per-plant DataLoaders for hierarchical training.

Usage:
    from src.data.plant_loaders import get_plant_dataloaders
    
    train_loader, val_loader, test_loader = get_plant_dataloaders(
        plant='wheat',
        batch_size=16,
        num_workers=4,
        image_size=512,
        augment=True,
    )
    
    for batch in train_loader:
        images = batch['image']      # (B, 3, H, W)
        masks = batch['mask']        # (B, 1, H, W)
        disease_idx = batch['disease_idx']  # (B,)
        break
"""
from torch.utils.data import DataLoader
from src.data.hierarchical_dataset import PlantDiseaseDataset
from pathlib import Path


def get_plant_dataloaders(
    plant: str,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 512,
    augment: bool = True,
    project_root: Path = None,
    shuffle_train: bool = True,
):
    """
    Create train/val/test dataloaders for a single plant.
    
    Args:
        plant: Plant name (e.g., 'wheat', 'tomato')
        batch_size: Batch size
        num_workers: Number of workers for data loading
        image_size: Image size
        augment: Apply augmentation to training data
        project_root: Project root (auto-detected if None)
        shuffle_train: Shuffle training data
    
    Returns:
        (train_loader, val_loader, test_loader)
    """
    if project_root is None:
        project_root = Path(__file__).parent.parent.parent
    
    # Create datasets
    train_dataset = PlantDiseaseDataset(
        plant=plant,
        split='train',
        image_size=image_size,
        augment=augment,
        project_root=project_root,
    )
    
    val_dataset = PlantDiseaseDataset(
        plant=plant,
        split='val',
        image_size=image_size,
        augment=False,
        project_root=project_root,
    )
    
    test_dataset = PlantDiseaseDataset(
        plant=plant,
        split='test',
        image_size=image_size,
        augment=False,
        project_root=project_root,
    )
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader, test_loader


def get_all_plants_dataloaders(
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 512,
    augment: bool = True,
    project_root: Path = None,
):
    """
    Get dataloaders for all plants.
    
    Returns:
        Dict[plant_name] -> (train_loader, val_loader, test_loader)
    """
    import json
    
    if project_root is None:
        project_root = Path(__file__).parent.parent.parent
    
    # Load plant summary
    summary_path = project_root / 'outputs' / 'manifests' / 'plant_summary.json'
    with open(summary_path, 'r') as f:
        plant_summary = json.load(f)
    
    loaders_dict = {}
    for plant in sorted(plant_summary.keys()):
        try:
            loaders = get_plant_dataloaders(
                plant=plant,
                batch_size=batch_size,
                num_workers=num_workers,
                image_size=image_size,
                augment=augment,
                project_root=project_root,
            )
            loaders_dict[plant] = loaders
            print(f"✓ Created loaders for {plant}")
        except Exception as e:
            print(f"✗ Failed to create loaders for {plant}: {e}")
    
    return loaders_dict


# Simple test
if __name__ == '__main__':
    # Test single plant
    print("Testing single plant (wheat)...")
    train_loader, val_loader, test_loader = get_plant_dataloaders(
        plant='wheat',
        batch_size=8,
        num_workers=0,  # Use 0 for testing
    )
    
    print(f"\n✓ Train loader batches: {len(train_loader)}")
    print(f"✓ Val loader batches: {len(val_loader)}")
    print(f"✓ Test loader batches: {len(test_loader)}")
    
    # Load one batch
    batch = next(iter(train_loader))
    print(f"\nBatch keys: {batch.keys()}")
    print(f"Image shape: {batch['image'].shape}")
    print(f"Mask shape: {batch['mask'].shape}")
    print(f"Disease idx shape: {batch['disease_idx'].shape}")
    print(f"Sample diseases: {batch['disease_name']}")
    
    print("\n✅ DataLoader test passed!")
