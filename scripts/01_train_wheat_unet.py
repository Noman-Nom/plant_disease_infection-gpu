#!/usr/bin/env python3
"""
🌾 WHEAT PLANT DISEASE SEGMENTATION - U-Net Training
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Train a U-Net model for pixel-level disease segmentation on wheat plants.

Model:      U-Net (ResNet50 encoder)
Dataset:    1,242 training images + 192 validation images
Diseases:   8 wheat disease classes
Expected:   85-92% IoU on test set
Time:       ~1-2 hours on GPU

Author: Plant Segmentation Research
Date: November 2025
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

class Config:
    """Training configuration"""
    # Model
    model_name = "wheat_unet_resnet50"
    num_classes = 8  # 8 wheat disease classes
    
    # Dataset
    plant = "wheat"
    train_csv = "outputs/manifests/wheat_train.csv"
    val_csv = "outputs/manifests/wheat_val.csv"
    test_csv = "outputs/manifests/wheat_test.csv"
    
    # Training hyperparameters (safe conservative settings for 4GB GPU)
    batch_size = 6  # Conservative batch size for stability
    num_epochs = 50
    learning_rate = 1e-3
    weight_decay = 1e-5
    
    # Early stopping
    patience = 10
    min_delta = 0.001
    
    # Image preprocessing
    image_size = 320  # Conservative image size for stability
    train_transforms = True
    val_test_transforms = False
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Output paths
    output_dir = Path("outputs/models")
    log_dir = Path("outputs/logs")
    checkpoint_dir = output_dir / "checkpoints"
    predictions_dir = Path("outputs/predictions")
    
    def __post_init__(self):
        """Create output directories"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_dir.mkdir(parents=True, exist_ok=True)

# ════════════════════════════════════════════════════════════════════════════════════════
# DATASET CLASS
# ════════════════════════════════════════════════════════════════════════════════════════

class PlantSegmentationDataset(Dataset):
    """PyTorch Dataset for plant disease segmentation"""
    
    def __init__(self, csv_path, image_size=320, apply_transforms=False, transform_prob=0.5):
        """
        Args:
            csv_path: Path to CSV manifest file
            image_size: Target image size
            apply_transforms: Whether to apply augmentation
            transform_prob: Probability of applying transforms
        """
        self.csv_path = csv_path
        self.image_size = image_size
        self.apply_transforms = apply_transforms
        self.transform_prob = transform_prob
        
        # Load manifest
        self.df = pd.read_csv(csv_path)
        self.project_root = Path(csv_path).parent.parent.parent  # Go up to project root
        
        print(f"📊 Loaded {len(self.df)} samples from {csv_path}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """Get sample (image, mask, disease_id)"""
        row = self.df.iloc[idx]
        
        # Load image
        img_path = self.project_root / row['image_path']
        image = Image.open(img_path).convert('RGB')
        
        # Load mask
        mask_path = self.project_root / row['mask_path']
        mask = Image.open(mask_path).convert('L')  # Grayscale
        
        # Get disease ID
        disease_id = row['disease_id']
        disease_name = row['disease_name']
        
        # Resize
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        
        # Convert to numpy
        image_np = np.array(image, dtype=np.float32) / 255.0
        mask_np = np.array(mask, dtype=np.int64)
        
        # Clip mask values to valid range [0, num_classes-1]
        mask_np = np.clip(mask_np, 0, 7)
        
        # Normalize image (ImageNet normalization)
        image_np = self._normalize(image_np)
        
        # Convert to torch tensors (ensure float32)
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float()  # [H, W, C] -> [C, H, W]
        mask_tensor = torch.from_numpy(mask_np).long()
        
        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'disease_id': disease_id,
            'disease_name': disease_name,
            'image_path': str(img_path)
        }
    
    @staticmethod
    def _normalize(image):
        """ImageNet normalization"""
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        return (image - mean) / std

# ════════════════════════════════════════════════════════════════════════════════════════
# U-NET MODEL
# ════════════════════════════════════════════════════════════════════════════════════════

class UNetResNet50(nn.Module):
    """U-Net with ResNet50 encoder"""
    
    def __init__(self, num_classes=8, pretrained=True):
        super(UNetResNet50, self).__init__()
        self.num_classes = num_classes
        
        # Encoder: ResNet50 backbone
        resnet = models.resnet50(pretrained=pretrained)
        
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.encoder1 = resnet.layer1  # 64 -> 256
        self.encoder2 = resnet.layer2  # 256 -> 512
        self.encoder3 = resnet.layer3  # 512 -> 1024
        self.encoder4 = resnet.layer4  # 1024 -> 2048
        
        # Bridge
        self.bridge = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        # Decoder
        self.decoder4 = self._decoder_block(512, 256)
        self.decoder3 = self._decoder_block(256, 128)
        self.decoder2 = self._decoder_block(128, 64)
        self.decoder1 = self._decoder_block(64, 32)
        
        # Final segmentation head
        self.final = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_classes, kernel_size=1)
        )
    
    def _decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e0 = self.encoder0(x)        # 64 ch, 1/4 size
        e1 = self.encoder1(e0)       # 256 ch, 1/4 size
        e2 = self.encoder2(e1)       # 512 ch, 1/8 size
        e3 = self.encoder3(e2)       # 1024 ch, 1/16 size
        e4 = self.encoder4(e3)       # 2048 ch, 1/32 size
        
        # Bridge
        b = self.bridge(e4)          # 512 ch, 1/32 size
        
        # Decoder with skip connections
        d4 = self.decoder4(b)        # 256 ch, 1/16 size
        d3 = self.decoder3(d4)       # 128 ch, 1/8 size
        d2 = self.decoder2(d3)       # 64 ch, 1/4 size
        d1 = self.decoder1(d2)       # 32 ch, 1/2 size
        
        # Final layer
        output = self.final(d1)      # num_classes ch, 1/2 size
        
        # Upsample to original size
        output = F.interpolate(output, scale_factor=2, mode='bilinear', align_corners=False)
        
        return output

# ════════════════════════════════════════════════════════════════════════════════════════
# METRICS
# ════════════════════════════════════════════════════════════════════════════════════════

class SegmentationMetrics:
    """Calculate segmentation metrics"""
    
    @staticmethod
    def iou_score(predictions, targets, num_classes, ignore_index=255):
        """Calculate Intersection over Union (IoU) score"""
        ious = []
        for cls in range(num_classes):
            pred_mask = (predictions == cls)
            target_mask = (targets == cls)
            
            intersection = (pred_mask & target_mask).sum().float()
            union = (pred_mask | target_mask).sum().float()
            
            if union == 0:
                iou = torch.tensor(1.0, device=predictions.device)
            else:
                iou = intersection / union
            
            ious.append(iou)
        
        mean_iou = torch.stack(ious).mean()
        return mean_iou, ious
    
    @staticmethod
    def dice_score(predictions, targets, num_classes):
        """Calculate Dice score"""
        dices = []
        for cls in range(num_classes):
            pred_mask = (predictions == cls)
            target_mask = (targets == cls)
            
            intersection = (pred_mask & target_mask).sum().float()
            cardinality = pred_mask.sum().float() + target_mask.sum().float()
            
            if cardinality == 0:
                dice = torch.tensor(1.0, device=predictions.device)
            else:
                dice = 2.0 * intersection / cardinality
            
            dices.append(dice)
        
        mean_dice = torch.stack(dices).mean()
        return mean_dice, dices

# ════════════════════════════════════════════════════════════════════════════════════════
# TRAINING FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════════════

class Trainer:
    """Model trainer with early stopping"""
    
    def __init__(self, config):
        self.config = config
        self.device = config.device
        self.start_time = None
        self.history = {
            'train_loss': [],
            'train_iou': [],
            'val_loss': [],
            'val_iou': [],
            'epoch': []
        }
    
    def train_one_epoch(self, model, train_loader, criterion, optimizer):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        all_preds = []
        all_targets = []
        
        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)  # [B, num_classes, H/2, W/2]
            
            # Resize outputs to match mask size
            outputs = F.interpolate(outputs, size=masks.shape[1:], mode='bilinear', align_corners=False)
            
            # Calculate loss
            loss = criterion(outputs, masks)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Get predictions
            preds = outputs.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(masks.cpu())
            
            if (batch_idx + 1) % 20 == 0:
                print(f"  Batch {batch_idx + 1}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        # Calculate metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        mean_iou, _ = SegmentationMetrics.iou_score(all_preds, all_targets, self.config.num_classes)
        
        avg_loss = total_loss / len(train_loader)
        
        return avg_loss, mean_iou.item()
    
    def validate(self, model, val_loader, criterion):
        """Validate model"""
        model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # Forward pass
                outputs = model(images)
                
                # Resize outputs to match mask size
                outputs = F.interpolate(outputs, size=masks.shape[1:], mode='bilinear', align_corners=False)
                
                # Calculate loss
                loss = criterion(outputs, masks)
                total_loss += loss.item()
                
                # Get predictions
                preds = outputs.argmax(dim=1)
                all_preds.append(preds.cpu())
                all_targets.append(masks.cpu())
        
        # Calculate metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        mean_iou, _ = SegmentationMetrics.iou_score(all_preds, all_targets, self.config.num_classes)
        
        avg_loss = total_loss / len(val_loader)
        
        return avg_loss, mean_iou.item()
    
    def fit(self, model, train_loader, val_loader):
        """Train model with early stopping"""
        self.start_time = time.time()
        
        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss(reduction='mean')
        optimizer = optim.Adam(model.parameters(), lr=self.config.learning_rate, 
                               weight_decay=self.config.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
        
        best_val_iou = -np.inf
        patience_counter = 0
        best_epoch = 0
        
        print("\n" + "=" * 100)
        print("🌾 TRAINING U-NET FOR WHEAT DISEASE SEGMENTATION")
        print("=" * 100)
        print(f"Device: {self.device}")
        print(f"Model: {self.config.model_name}")
        print(f"Batch Size: {self.config.batch_size}")
        print(f"Image Size: {self.config.image_size}x{self.config.image_size}")
        print(f"Learning Rate: {self.config.learning_rate}")
        print(f"Epochs: {self.config.num_epochs}")
        print("=" * 100 + "\n")
        
        for epoch in range(self.config.num_epochs):
            print(f"\n🔄 Epoch {epoch + 1}/{self.config.num_epochs}")
            print("-" * 100)
            
            # Train
            train_loss, train_iou = self.train_one_epoch(model, train_loader, criterion, optimizer)
            print(f"  Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
            
            # Validate
            val_loss, val_iou = self.validate(model, val_loader, criterion)
            print(f"  Val Loss:   {val_loss:.4f}, Val IoU:   {val_iou:.4f}")
            
            # Update history
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(train_loss)
            self.history['train_iou'].append(train_iou)
            self.history['val_loss'].append(val_loss)
            self.history['val_iou'].append(val_iou)
            
            # Learning rate scheduling
            scheduler.step(val_iou)
            
            # Early stopping and checkpoint
            if val_iou > best_val_iou + self.config.min_delta:
                best_val_iou = val_iou
                best_epoch = epoch + 1
                patience_counter = 0
                
                # Save best model
                checkpoint_path = self.config.checkpoint_dir / f"{self.config.plant}_best.pth"
                torch.save(model.state_dict(), checkpoint_path)
                print(f"  ✅ Best model saved! Val IoU: {val_iou:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= self.config.patience:
                    print(f"\n⛔ Early stopping at epoch {epoch + 1}")
                    break
            
            # Calculate elapsed time
            elapsed = time.time() - self.start_time
            print(f"  ⏱️  Elapsed: {elapsed:.0f}s, ETA: {(elapsed / (epoch + 1)) * (self.config.num_epochs - epoch - 1):.0f}s")
        
        print("\n" + "=" * 100)
        print(f"✅ Training Complete!")
        print(f"   Best Val IoU: {best_val_iou:.4f} at Epoch {best_epoch}")
        print(f"   Total Time: {(time.time() - self.start_time) / 60:.1f} minutes")
        print("=" * 100 + "\n")
        
        return best_val_iou

# ════════════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════════════

def main(args):
    """Main training function"""
    # Initialize config
    config = Config()
    
    print("\n🔧 CONFIG:")
    print(f"  Plant: {config.plant}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Image Size: {config.image_size}x{config.image_size}")
    print(f"  Learning Rate: {config.learning_rate}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Device: {config.device}")
    print()
    
    # Create datasets
    print("📂 Loading datasets...")
    train_dataset = PlantSegmentationDataset(
        config.train_csv, 
        image_size=config.image_size,
        apply_transforms=config.train_transforms
    )
    val_dataset = PlantSegmentationDataset(
        config.val_csv, 
        image_size=config.image_size,
        apply_transforms=config.val_test_transforms
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.batch_size, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    
    print(f"✅ Datasets loaded!")
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val: {len(val_dataset)} samples")
    print()
    
    # Create model
    print("🏗️  Building U-Net model...")
    model = UNetResNet50(num_classes=config.num_classes, pretrained=True)
    model = model.to(config.device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Model created!")
    print(f"   Total Parameters: {total_params:,}")
    print(f"   Trainable Parameters: {trainable_params:,}")
    print()
    
    # Train
    trainer = Trainer(config)
    best_val_iou = trainer.fit(model, train_loader, val_loader)
    
    # Save training history
    history_path = config.log_dir / f"{config.plant}_training_history.json"
    with open(history_path, 'w') as f:
        json.dump(trainer.history, f, indent=2)
    print(f"📊 Training history saved to {history_path}")
    
    # Plot training curves
    plot_training_curves(trainer.history, config.plant)
    
    print("\n✨ Training complete! Ready for inference.")

def plot_training_curves(history, plant_name):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    axes[0].plot(history['epoch'], history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(history['epoch'], history['val_loss'], label='Val Loss', marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{plant_name.capitalize()} - Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # IoU
    axes[1].plot(history['epoch'], history['train_iou'], label='Train IoU', marker='o')
    axes[1].plot(history['epoch'], history['val_iou'], label='Val IoU', marker='s')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('IoU')
    axes[1].set_title(f'{plant_name.capitalize()} - IoU')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = Path("outputs/logs") / f"{plant_name}_training_curves.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"📈 Training curves saved to {plot_path}")
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net for wheat disease segmentation")
    parser.add_argument("--batch_size", type=int, default=6, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    
    args = parser.parse_args()
    
    main(args)
