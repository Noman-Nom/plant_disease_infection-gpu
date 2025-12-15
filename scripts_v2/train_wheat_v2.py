#!/usr/bin/env python3
"""
🌾 WHEAT DISEASE SEGMENTATION - CLEAN TRAINING SCRIPT (V2)

Features:
✓ Uses validated WheatDiseaseDataset (100% correct mapping)
✓ Clean folder structure (scripts_v2, datasets_v2, models_v2)
✓ Focal Loss + Weighted Sampler for extreme class imbalance
✓ Early stopping + model checkpointing
✓ Comprehensive logging and validation metrics
✓ Saves all outputs in organized folder structure

Author: Plant Segmentation Research
Date: December 2025
"""

import os
import sys
import json
import time
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import torch.nn.functional as F

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')

# Add datasets_v2 to path
sys.path.insert(0, str(Path(__file__).parent.parent / "datasets_v2"))
from wheat_dataset import WheatDiseaseDataset

# ════════════════════════════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════════════════════════════

class Config:
    # Paths
    output_dir = Path("models_v2")
    checkpoint_dir = output_dir / "checkpoints"
    logs_dir = output_dir / "logs"
    
    # Model
    num_classes = 9  # Will be auto-detected from dataset
    image_size = 320
    
    # Training
    batch_size = 6
    num_epochs = 50
    learning_rate = 0.001
    weight_decay = 1e-5
    
    # Early stopping
    early_stopping_patience = 10
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def __post_init__(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

config = Config()
config.__post_init__()

# ════════════════════════════════════════════════════════════════════════════════════════
# FOCAL LOSS
# ════════════════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """Focal Loss for extreme class imbalance"""
    
    def __init__(self, weight=None, gamma=2.0, alpha=0.25):
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma
        self.alpha = alpha
    
    def forward(self, logits, targets):
        b, c, h, w = logits.shape
        logits_reshaped = logits.permute(0, 2, 3, 1).reshape(-1, c)
        targets_reshaped = targets.reshape(-1)
        
        ce_loss = F.cross_entropy(logits_reshaped, targets_reshaped, weight=self.weight, reduction='none')
        p = F.softmax(logits_reshaped, dim=1)
        p_t = p.gather(1, targets_reshaped.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - p_t) ** self.gamma
        focal_loss = self.alpha * focal_weight * ce_loss
        
        return focal_loss.mean()

# ════════════════════════════════════════════════════════════════════════════════════════
# WEIGHTED SAMPLER (oversample rare disease images)
# ════════════════════════════════════════════════════════════════════════════════════════

class DiseaseOversampler(torch.utils.data.Sampler):
    """Oversample images with rare diseases"""
    
    def __init__(self, dataset, oversample_factor=5.0):
        self.dataset = dataset
        self.oversample_factor = oversample_factor
        
        df = dataset.df
        disease_counts = df['disease_id'].value_counts()
        
        weights = np.ones(len(df))
        for idx, row in df.iterrows():
            disease_id = row['disease_id']
            count = disease_counts[disease_id]
            weights[idx] = 1.0 / count
        
        weights = weights / weights.sum() * len(weights)
        weights = np.power(weights, self.oversample_factor)
        weights = weights / weights.sum() * len(weights)
        
        self.weights = torch.tensor(weights, dtype=torch.float64)
    
    def __iter__(self):
        indices = torch.multinomial(self.weights, len(self.weights), replacement=True)
        return iter(indices.tolist())
    
    def __len__(self):
        return len(self.dataset)

# ════════════════════════════════════════════════════════════════════════════════════════
# U-NET MODEL
# ════════════════════════════════════════════════════════════════════════════════════════

class UNetResNet50(nn.Module):
    """U-Net with ResNet50 encoder"""
    
    def __init__(self, num_classes=9, pretrained=True):
        super().__init__()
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
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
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
    """Calculate class weights based on pixel distribution"""
    logger.info("📊 Calculating class weights...")
    
    class_counts = np.zeros(num_classes, dtype=np.float64)
    
    for images, masks in train_loader:
        for mask in masks:
            unique, counts = np.unique(mask.numpy(), return_counts=True)
            for cls, count in zip(unique, counts):
                if 0 <= cls < num_classes:
                    class_counts[cls] += count
    
    # Avoid division by zero
    class_counts = np.maximum(class_counts, 1.0)
    
    # Inverse frequency weighting
    total_pixels = class_counts.sum()
    raw_weights = total_pixels / (num_classes * class_counts)
    
    # Normalize to mean=1
    class_weights = raw_weights / np.mean(raw_weights)
    
    # Clip to avoid extremes
    class_weights = np.clip(class_weights, 0.5, 10.0)
    
    logger.info("Class Weights:")
    for c, w in enumerate(class_weights):
        logger.info(f"  Class {c}: {w:.4f}")
    
    return torch.tensor(class_weights, dtype=torch.float32)

def calculate_iou(pred, target, num_classes):
    """Calculate per-class IoU"""
    iou_scores = []
    for cls in range(num_classes):
        pred_mask = (pred == cls).float()
        target_mask = (target == cls).float()
        
        intersection = (pred_mask * target_mask).sum()
        union = ((pred_mask + target_mask) > 0).sum()
        
        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = intersection / union
        
        iou_scores.append(iou.item())
    
    return np.array(iou_scores)

# ════════════════════════════════════════════════════════════════════════════════════════
# TRAINER
# ════════════════════════════════════════════════════════════════════════════════════════

class Trainer:
    def __init__(self, model, train_loader, val_loader, num_classes, class_weights, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.config = config
        self.device = config.device
        
        self.criterion = FocalLoss(weight=class_weights.to(self.device), gamma=2.0, alpha=0.25)
        self.optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        
        self.history = {
            'epoch': [],
            'train_loss': [],
            'train_iou': [],
            'val_loss': [],
            'val_iou': []
        }
        
        self.best_val_iou = 0
        self.patience_counter = 0
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        total_iou = np.zeros(self.num_classes)
        
        for batch_idx, batch in enumerate(self.train_loader):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()
            
            with torch.no_grad():
                predictions = outputs.argmax(dim=1)
                iou = calculate_iou(predictions, masks, self.num_classes)
                total_iou += iou
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 50 == 0:
                logger.info(f"  Batch {batch_idx + 1}/{len(self.train_loader)}: Loss={loss.item():.4f}")
        
        avg_loss = total_loss / len(self.train_loader)
        avg_iou = (total_iou / len(self.train_loader)).mean()
        
        return avg_loss, avg_iou
    
    def val_epoch(self):
        self.model.eval()
        total_loss = 0
        total_iou = np.zeros(self.num_classes)
        
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                
                predictions = outputs.argmax(dim=1)
                iou = calculate_iou(predictions, masks, self.num_classes)
                total_iou += iou
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        avg_iou = (total_iou / len(self.val_loader)).mean()
        
        return avg_loss, avg_iou
    
    def train(self):
        logger.info("\n" + "="*80)
        logger.info("🚀 STARTING TRAINING")
        logger.info("="*80)
        
        for epoch in range(self.config.num_epochs):
            start_time = time.time()
            
            train_loss, train_iou = self.train_epoch()
            val_loss, val_iou = self.val_epoch()
            
            epoch_time = time.time() - start_time
            
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(train_loss)
            self.history['train_iou'].append(train_iou)
            self.history['val_loss'].append(val_loss)
            self.history['val_iou'].append(val_iou)
            
            logger.info(f"\nEpoch [{epoch + 1}/{self.config.num_epochs}] ({epoch_time:.1f}s)")
            logger.info(f"  Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f}")
            logger.info(f"  Val Loss:   {val_loss:.4f} | Val IoU:   {val_iou:.4f}")
            
            if val_iou > self.best_val_iou:
                self.best_val_iou = val_iou
                self.patience_counter = 0
                
                checkpoint_path = self.config.checkpoint_dir / "wheat_best.pth"
                torch.save(self.model.state_dict(), checkpoint_path)
                logger.info(f"  ✅ Best model saved! (IoU: {val_iou:.4f})")
            else:
                self.patience_counter += 1
            
            if self.patience_counter >= self.config.early_stopping_patience:
                logger.info(f"\n⏸️  Early stopping! (patience: {self.patience_counter})")
                break
        
        logger.info("\n" + "="*80)
        logger.info("✅ TRAINING COMPLETE!")
        logger.info("="*80)
        
        return self.history

# ════════════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════════════

def main():
    logger.info("\n" + "="*80)
    logger.info("🌾 WHEAT DISEASE SEGMENTATION - TRAINING (V2)")
    logger.info("="*80)
    
    # Load datasets with 100% validated mapping
    logger.info("\n📂 Loading datasets...")
    train_dataset = WheatDiseaseDataset('outputs/manifests/wheat_train.csv', validate=True, verbose=True)
    val_dataset = WheatDiseaseDataset('outputs/manifests/wheat_val.csv', validate=True, verbose=True)
    
    num_classes = train_dataset.num_classes
    
    logger.info(f"\n✓ Detected {num_classes} classes")
    logger.info(f"✓ Train: {len(train_dataset)} samples")
    logger.info(f"✓ Val: {len(val_dataset)} samples")
    
    # Create data loaders with weighted sampling
    train_sampler = DiseaseOversampler(train_dataset, oversample_factor=5.0)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=train_sampler,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Calculate class weights
    class_weights = calculate_class_weights(train_loader, num_classes)
    
    # Create model
    logger.info(f"\n🧠 Creating U-Net model (num_classes={num_classes})...")
    model = UNetResNet50(num_classes=num_classes, pretrained=True)
    model = model.to(config.device)
    
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"   Parameters: {total_params:,}")
    
    # Train
    trainer = Trainer(model, train_loader, val_loader, num_classes, class_weights, config)
    history = trainer.train()
    
    # Save history
    history_path = config.logs_dir / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    logger.info(f"\n💾 Training history saved to {history_path}")
    logger.info(f"💾 Best model saved to {config.checkpoint_dir / 'wheat_best.pth'}")
    logger.info("\n✅ Training complete!")

if __name__ == "__main__":
    # Disable cuDNN for stability
    torch.backends.cudnn.enabled = False
    torch.manual_seed(42)
    np.random.seed(42)
    
    main()
