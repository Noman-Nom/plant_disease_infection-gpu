#!/usr/bin/env python3
"""
🌾 WHEAT PLANT DISEASE SEGMENTATION - U-Net Training WITH CLASS WEIGHTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

FIX FOR CLASS IMBALANCE ISSUE: Uses weighted CrossEntropyLoss to properly learn disease classes

Key improvements:
- ✓ Calculates class weights based on pixel distribution in training data
- ✓ Penalizes misclassification of rare disease classes
- ✓ Should detect ALL 8 disease types (not just Background + Healthy)

Train a weighted U-Net model for pixel-level disease segmentation on wheat plants.

Model:      U-Net (ResNet50 encoder)
Dataset:    1,242 training images + 192 validation images
Diseases:   8 wheat disease classes
Expected:   Much better disease detection with class weights!

Author: Plant Segmentation Research
Date: December 2025
"""

import os
import sys
import json
import time
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import torch.nn.functional as F

# Suppress warnings
warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════════════════════════════
# FOCAL LOSS (for extreme class imbalance)
# ════════════════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """Focal Loss for handling extreme class imbalance (Lin et al., RetinaNet)"""
    
    def __init__(self, weight=None, gamma=2.0, alpha=0.25, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma  # focusing parameter (higher = focus more on hard examples)
        self.alpha = alpha  # weighting of positive class
        self.reduction = reduction
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W) model output
            targets: (B, H, W) ground truth class indices
        Returns:
            focal loss value
        """
        # Reshape for CE loss
        b, c, h, w = logits.shape
        logits_reshaped = logits.permute(0, 2, 3, 1).reshape(-1, c)
        targets_reshaped = targets.reshape(-1)

        # Compute CE loss
        ce_loss = F.cross_entropy(logits_reshaped, targets_reshaped, weight=self.weight, reduction='none')
        
        # Compute softmax probabilities
        p = F.softmax(logits_reshaped, dim=1)
        p_t = p.gather(1, targets_reshaped.unsqueeze(1)).squeeze(1)
        
        # Compute focal weight: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply focal weight to CE loss
        focal_loss = self.alpha * focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Enable CUDA memory optimization
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Disable cuDNN backends for stability with RTX cards
torch.backends.cudnn.enabled = False

# ════════════════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════════════

class TrainingConfig:
    """Training configuration"""
    # Model
    model_name = "wheat_unet_resnet50_weighted"
    num_classes = 8
    plant = "wheat"
    
    # Training parameters
    batch_size = 6  # Optimized for 4GB GPU
    num_epochs = 50
    learning_rate = 0.001
    weight_decay = 1e-5
    
    # Image
    image_size = 320  # Reduced for GPU memory
    
    # Data paths
    train_csv = "outputs/manifests/wheat_train.csv"
    val_csv = "outputs/manifests/wheat_val.csv"
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Output paths
    output_dir = Path("outputs/models/checkpoints")
    log_dir = Path("outputs/logs")
    
    # Early stopping
    early_stopping_patience = 10
    early_stopping_threshold = 0.001
    
    def __post_init__(self):
        """Create output directories"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

config = TrainingConfig()
config.__post_init__()

# ════════════════════════════════════════════════════════════════════════════════════════
# WEIGHTED SAMPLER (for oversampling rare-disease images)
# ════════════════════════════════════════════════════════════════════════════════════════

class RareDiseaseOversampler(torch.utils.data.Sampler):
    """Sampler that oversamples images containing rare diseases"""
    
    def __init__(self, dataset, oversample_factor=2.0):
        """
        Args:
            dataset: PlantSegmentationDataset with df attribute
            oversample_factor: how much to oversample rare-class images (default 2x)
        """
        self.dataset = dataset
        self.oversample_factor = oversample_factor
        
        # Compute image-level weights based on disease rarity
        df = dataset.df
        disease_counts = df['disease_id'].value_counts()
        
        # Image weight = 1 / (freq of its disease)
        weights = np.ones(len(df))
        for idx, row in df.iterrows():
            disease_id = row['disease_id']
            count = disease_counts[disease_id]
            # Inverse frequency weighting
            weights[idx] = 1.0 / count
        
        # Normalize and apply oversample factor
        weights = weights / weights.sum() * len(weights)
        weights = np.power(weights, self.oversample_factor)  # boost rare images
        weights = weights / weights.sum() * len(weights)
        
        self.weights = torch.tensor(weights, dtype=torch.float64)
    
    def __iter__(self):
        # Sample with replacement using weights (can repeat rare images)
        indices = torch.multinomial(self.weights, len(self.weights), replacement=True)
        return iter(indices.tolist())
    
    def __len__(self):
        return len(self.dataset)

# ════════════════════════════════════════════════════════════════════════════════════════
# DATASET
# ════════════════════════════════════════════════════════════════════════════════════════

class PlantSegmentationDataset(Dataset):
    """Plant segmentation dataset"""
    
    def __init__(self, csv_file, image_size=320):
        """Initialize dataset"""
        self.df = pd.read_csv(csv_file)
        self.image_size = image_size

        # Build mapping from ACTUAL pixel values in masks -> local class index
        # The manifest disease_id does NOT match actual mask pixel values (they are +1 off!)
        # So we scan the actual mask files to find all unique non-zero pixel values
        
        actual_pixel_values = set()
        for idx, row in self.df.iterrows():
            mask_path = Path(row['mask_path'])
            if mask_path.exists():
                try:
                    mask_np = np.array(Image.open(mask_path))
                    non_bg = np.unique(mask_np)
                    non_bg = non_bg[non_bg != 0]  # Exclude background (0)
                    actual_pixel_values.update(non_bg.tolist())
                except Exception:
                    pass
        
        # Create mapping: actual_pixel_value -> local class index (1..N)
        # Map in sorted order for consistency
        sorted_pixel_values = sorted(actual_pixel_values)
        self.id2class = {int(pv): (idx + 1) for idx, pv in enumerate(sorted_pixel_values)}
        # Number of classes = background (0) + number of unique diseases
        self.num_classes = 1 + len(self.id2class)
    
    def __len__(self):
        """Dataset length"""
        return len(self.df)
    
    def __getitem__(self, idx):
        """Get item"""
        row = self.df.iloc[idx]
        image_path = row['image_path']
        mask_path = row['mask_path']
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        image_np = np.array(image, dtype=np.float32) / 255.0
        
        # Normalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = (image_np - mean) / std
        
        # Load mask
        mask = Image.open(mask_path)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        mask_np = np.array(mask, dtype=np.int64)

        # Remap global disease ids (pixel values) to local class indices
        # Background assumed to be 0 in original masks
        remapped = np.zeros_like(mask_np, dtype=np.int64)
        for global_id, local_idx in self.id2class.items():
            remapped[mask_np == int(global_id)] = int(local_idx)

        mask_np = remapped
        
        # Convert to tensors
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask_np).long()
        
        return image_tensor, mask_tensor

# ════════════════════════════════════════════════════════════════════════════════════════
# U-NET MODEL
# ════════════════════════════════════════════════════════════════════════════════════════

class UNetResNet50(nn.Module):
    """U-Net with ResNet50 encoder"""
    
    def __init__(self, num_classes=8, pretrained=True):
        super(UNetResNet50, self).__init__()
        self.num_classes = num_classes
        
        resnet = models.resnet50(pretrained=pretrained)
        
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        self.bridge = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        self.decoder4 = self._decoder_block(512, 256)
        self.decoder3 = self._decoder_block(256, 128)
        self.decoder2 = self._decoder_block(128, 64)
        self.decoder1 = self._decoder_block(64, 32)
        
        self.final = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_classes, kernel_size=1)
        )
    
    def _decoder_block(self, in_channels, out_channels):
        """Decoder block"""
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """Forward pass"""
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        
        b = self.bridge(e4)
        
        d4 = self.decoder4(b)
        d3 = self.decoder3(d4)
        d2 = self.decoder2(d3)
        d1 = self.decoder1(d2)
        
        output = self.final(d1)
        output = F.interpolate(output, scale_factor=2, mode='bilinear', align_corners=False)
        
        return output

# ════════════════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════════════

def calculate_class_weights(train_loader, num_classes):
    """Calculate class weights based on pixel distribution in training data"""
    print("\n📊 Calculating class weights from training data...")
    
    class_counts = np.zeros(num_classes, dtype=np.float64)
    total_pixels = 0

    for images, masks in train_loader:
        for mask in masks:
            unique, counts = np.unique(mask.numpy(), return_counts=True)
            for cls, count in zip(unique, counts):
                cls_i = int(cls)
                if 0 <= cls_i < num_classes:
                    class_counts[cls_i] += int(count)
                    total_pixels += int(count)

    # Avoid division by zero: set minimum count to 1 for classes that didn't appear
    class_counts = np.maximum(class_counts, 1.0)

    # Calculate weights inversely proportional to class frequency
    raw_weights = (total_pixels / (num_classes * class_counts)).astype(np.float64)

    # Normalize raw weights to mean=1
    if np.mean(raw_weights) > 0:
        class_weights = raw_weights / np.mean(raw_weights)
    else:
        class_weights = np.ones_like(raw_weights)

    # Clip extreme values to keep training stable (avoid zeroing-out classes)
    # Lower bound ensures common classes are still learned; upper bound prevents runaway gradients
    min_weight, max_weight = 0.5, 10.0
    class_weights = np.clip(class_weights, min_weight, max_weight)

    # Build human-friendly class names if possible
    class_names = {i: f"Class_{i}" for i in range(num_classes)}
    try:
        ds = train_loader.dataset
        if hasattr(ds, 'df') and hasattr(ds, 'id2class'):
            # invert id2class: local_idx -> global_id
            inv = {v: k for k, v in ds.id2class.items()}
            class_names[0] = 'Background'
            for local_idx in range(1, num_classes):
                gid = inv.get(local_idx, None)
                if gid is not None:
                    names = ds.df[ds.df['disease_id'] == gid]['disease_name'].unique()
                    class_names[local_idx] = names[0] if len(names) > 0 else f'disease_{gid}'
                else:
                    class_names[local_idx] = f'class_{local_idx}'
    except Exception:
        pass

    print("\n🎯 CLASS WEIGHTS (for weighted loss):")
    print("-" * 60)
    for cls, weight in enumerate(class_weights):
        name = class_names.get(cls, f'class_{cls}')
        print(f"  Class {cls} ({name:30s}): {weight:8.4f}")
    print("-" * 60)

    return torch.tensor(class_weights, dtype=torch.float32)

def calculate_iou(predictions, targets):
    """Calculate Intersection over Union"""
    iou_scores = []
    
    for cls in range(config.num_classes):
        pred_mask = (predictions == cls).astype(np.float32)
        target_mask = (targets == cls).astype(np.float32)
        
        intersection = (pred_mask * target_mask).sum()
        union = ((pred_mask + target_mask) > 0).sum()
        
        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = intersection / union
        
        iou_scores.append(iou)
    
    return np.array(iou_scores).mean()

# ════════════════════════════════════════════════════════════════════════════════════════
# TRAINER
# ════════════════════════════════════════════════════════════════════════════════════════

class Trainer:
    """Model trainer with weighted loss"""
    
    def __init__(self, model, train_loader, val_loader, config, class_weights):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = config.device
        
        # Use Focal Loss for extreme class imbalance (better than weighted CE for pixel-level imbalance)
        self.criterion = FocalLoss(weight=class_weights.to(self.device), gamma=2.0, alpha=0.25)
        self.optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        
        # History
        self.history = {
            'train_loss': [],
            'train_iou': [],
            'val_loss': [],
            'val_iou': [],
            'epoch': []
        }
        
        self.best_val_iou = 0
        self.patience_counter = 0
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_iou = 0
        
        for batch_idx, (images, masks) in enumerate(self.train_loader):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            
            # Backward
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            predictions = outputs.argmax(dim=1)
            iou = calculate_iou(predictions.cpu().numpy().flatten(), masks.cpu().numpy().flatten())
            
            total_loss += loss.item()
            total_iou += iou
            
            if (batch_idx + 1) % 50 == 0:
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)}: Loss={loss.item():.4f}, IoU={iou:.4f}")
        
        avg_loss = total_loss / len(self.train_loader)
        avg_iou = total_iou / len(self.train_loader)
        
        return avg_loss, avg_iou
    
    def val_epoch(self):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        total_iou = 0
        
        with torch.no_grad():
            for images, masks in self.val_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                
                predictions = outputs.argmax(dim=1)
                iou = calculate_iou(predictions.cpu().numpy().flatten(), masks.cpu().numpy().flatten())
                
                total_loss += loss.item()
                total_iou += iou
        
        avg_loss = total_loss / len(self.val_loader)
        avg_iou = total_iou / len(self.val_loader)
        
        return avg_loss, avg_iou
    
    def train(self):
        """Train model"""
        print("\n" + "=" * 80)
        print("🚀 STARTING TRAINING WITH CLASS WEIGHTS")
        print("=" * 80)
        
        for epoch in range(self.config.num_epochs):
            start_time = time.time()
            
            train_loss, train_iou = self.train_epoch()
            val_loss, val_iou = self.val_epoch()
            
            epoch_time = time.time() - start_time
            
            # Save history
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(train_loss)
            self.history['train_iou'].append(train_iou)
            self.history['val_loss'].append(val_loss)
            self.history['val_iou'].append(val_iou)
            
            print(f"\nEpoch [{epoch + 1}/{self.config.num_epochs}] ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f}")
            print(f"  Val Loss:   {val_loss:.4f} | Val IoU:   {val_iou:.4f}")
            
            # Save best model
            if val_iou > self.best_val_iou:
                self.best_val_iou = val_iou
                self.patience_counter = 0
                
                checkpoint_path = self.config.output_dir / "wheat_best_focal.pth"
                torch.save(self.model.state_dict(), checkpoint_path)
                print(f"  ✅ Best model saved! (IoU: {val_iou:.4f})")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"\n⏸️  Early stopping triggered! (patience: {self.patience_counter})")
                break
        
        print("\n" + "=" * 80)
        print("✅ TRAINING COMPLETE!")
        print("=" * 80)
        print(f"Best validation IoU: {self.best_val_iou:.4f}")
        
        return self.history

# ════════════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════════════

def main():
    """Main training function"""
    print("\n" + "=" * 80)
    print("🌾 WHEAT DISEASE SEGMENTATION - TRAINING WITH FOCAL LOSS & WEIGHTED SAMPLING")
    print("=" * 80)
    print(f"\n📊 Configuration:")
    print(f"  Model: {config.model_name}")
    print(f"  Device: {config.device}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Image Size: {config.image_size}×{config.image_size}")
    print(f"  Learning Rate: {config.learning_rate}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Early Stopping Patience: {config.early_stopping_patience}")
    print(f"  Loss: Focal Loss (gamma=2.0, alpha=0.25) with class weights")
    print(f"  Sampling: Rare-disease image oversampling (2x)")
    print(f"  Expected: Disease class IoU should improve from 0.0 to 0.3+ range")
    
    # Load datasets
    print(f"\n📂 Loading datasets...")
    train_dataset = PlantSegmentationDataset(config.train_csv, config.image_size)
    val_dataset = PlantSegmentationDataset(config.val_csv, config.image_size)

    # If datasets remapped class indices, update config.num_classes accordingly
    # Use training manifest to determine number of classes (background + unique diseases)
    try:
        config.num_classes = int(getattr(train_dataset, 'num_classes', config.num_classes))
    except Exception:
        # fall back to configured value
        pass
    
    # Use weighted sampler to oversample rare-disease images (2x oversampling)
    train_sampler = RareDiseaseOversampler(train_dataset, oversample_factor=2.0)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, sampler=train_sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)
    
    print(f"  ✓ Training samples: {len(train_dataset)}")
    print(f"  ✓ Validation samples: {len(val_dataset)}")
    print(f"  ✓ Detected classes (including background): {config.num_classes}")
    
    # Calculate class weights
    class_weights = calculate_class_weights(train_loader, config.num_classes)
    
    # Create model (use num_classes discovered from dataset)
    print(f"\n🧠 Creating model... (num_classes={config.num_classes})")
    model = UNetResNet50(num_classes=int(config.num_classes), pretrained=True)
    model = model.to(config.device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ Model: U-Net ResNet50")
    print(f"  ✓ Parameters: {total_params:,}")
    
    # Train
    trainer = Trainer(model, train_loader, val_loader, config, class_weights)
    history = trainer.train()
    
    # Save history
    history_path = config.log_dir / "wheat_training_history_focal.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n💾 Saved training history to {history_path}")
    
    print("\n✅ FOCAL LOSS TRAINING COMPLETE!")
    print(f"\n🎯 Model saved to: outputs/models/checkpoints/wheat_best_focal.pth")
    print(f"📊 History saved to: outputs/logs/wheat_training_history_focal.json")
    print(f"\n💡 Next step: Run inference to validate disease detection improvements!")

if __name__ == "__main__":
    main()
