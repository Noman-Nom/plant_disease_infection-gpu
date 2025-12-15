#!/usr/bin/env python3
"""
🌾 WHEAT DISEASE SEGMENTATION - Inference & Visualization
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Load trained model and perform inference on test images.

Features:
- Load best trained model
- Test on test set
- Visualize segmentation results
- Generate disease predictions
- Create output visualizations

Author: Plant Segmentation Research
Date: December 2025
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import torch.nn.functional as F

# Suppress warnings
warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════════════

class InferenceConfig:
    """Inference configuration"""
    # Model
    model_name = "wheat_unet_resnet50"
    num_classes = 8
    plant = "wheat"
    
    # Checkpoint
    checkpoint_path = Path("outputs/models/checkpoints/wheat_best.pth")
    
    # Dataset
    test_csv = "outputs/manifests/wheat_test.csv"
    
    # Inference
    image_size = 320
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Output paths
    output_dir = Path("outputs/predictions")
    viz_dir = output_dir / "visualizations"
    masks_dir = output_dir / "segmentation_masks"
    
    # Disease mapping
    disease_mapping = {
        0: "Background",
        1: "Leaf Rust",
        2: "Powdery Mildew",
        3: "Tan Spot",
        4: "Septoria",
        5: "Fusarium Head Blight",
        6: "Spike Albinism",
        7: "Plant Tissue (Segmented)"
    }
    
    # Color mapping for visualization (RGB)
    disease_colors = {
        0: (220, 220, 220),  # Background - light gray
        1: (255, 0, 0),      # Leaf Rust - red
        2: (255, 165, 0),    # Powdery Mildew - orange
        3: (255, 255, 0),    # Tan Spot - yellow
        4: (128, 0, 128),    # Septoria - purple
        5: (255, 0, 255),    # Fusarium - magenta
        6: (0, 255, 0),      # Spike Albinism - green
        7: (0, 200, 255)     # Plant Tissue - bright cyan/blue
    }
    
    def __post_init__(self):
        """Create output directories"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.viz_dir.mkdir(parents=True, exist_ok=True)
        self.masks_dir.mkdir(parents=True, exist_ok=True)

# ════════════════════════════════════════════════════════════════════════════════════════
# DATASET CLASS
# ════════════════════════════════════════════════════════════════════════════════════════

class PlantSegmentationDataset(Dataset):
    """PyTorch Dataset for plant disease segmentation"""
    
    def __init__(self, csv_path, image_size=320):
        self.csv_path = csv_path
        self.image_size = image_size
        self.df = pd.read_csv(csv_path)
        self.project_root = Path(csv_path).parent.parent.parent

        # Filter out rows whose image or mask files are missing on disk to avoid DataLoader worker crashes.
        missing_rows = []
        valid_indices = []
        for idx, row in self.df.iterrows():
            img_path = self.project_root / row['image_path']
            mask_path = self.project_root / row['mask_path']
            if not img_path.exists() or not mask_path.exists():
                missing_rows.append((idx, str(img_path), str(mask_path)))
            else:
                valid_indices.append(idx)

        if missing_rows:
            print(f"⚠️  Warning: {len(missing_rows)} manifest rows reference missing files and will be skipped.")
            # Print a small sample of missing entries for debugging
            for m in missing_rows[:10]:
                print(f"   - Row {m[0]} missing: image={m[1]} mask={m[2]}")

        # Keep only valid rows
        if len(valid_indices) < len(self.df):
            self.df = self.df.loc[valid_indices].reset_index(drop=True)
        
        # Build mapping from ACTUAL pixel values in masks -> local class index
        # The manifest disease_id does NOT match actual mask pixel values (they are +1 off!)
        # So we scan the actual mask files to find all unique non-zero pixel values
        actual_pixel_values = set()
        for idx, row in self.df.iterrows():
            mask_path = self.project_root / row['mask_path']
            if mask_path.exists():
                try:
                    mask_np = np.array(Image.open(mask_path))
                    non_bg = np.unique(mask_np)
                    non_bg = non_bg[non_bg != 0]  # Exclude background (0)
                    actual_pixel_values.update(non_bg.tolist())
                except Exception:
                    pass
        
        # Create mapping: actual_pixel_value -> local class index (1..N)
        sorted_pixel_values = sorted(actual_pixel_values)
        self.id2class = {int(pv): (idx + 1) for idx, pv in enumerate(sorted_pixel_values)}
        self.num_classes = 1 + len(self.id2class)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_path = self.project_root / row['image_path']
        image = Image.open(img_path).convert('RGB')
        
        # Load mask
        mask_path = self.project_root / row['mask_path']
        mask = Image.open(mask_path).convert('L')
        
        # Get disease info
        disease_id = row['disease_id']
        disease_name = row['disease_name']
        
        # Resize
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        
        # Convert to numpy
        image_np = np.array(image, dtype=np.float32) / 255.0
        mask_np = np.array(mask, dtype=np.int64)

        # Remap global disease ids in mask to local indices used for training/inference
        remapped = np.zeros_like(mask_np, dtype=np.int64)
        for global_id, local_idx in self.id2class.items():
            remapped[mask_np == int(global_id)] = int(local_idx)
        mask_np = remapped
        
        # Normalize image
        image_np = self._normalize(image_np)
        
        # Convert to torch tensors
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float()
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
# U-NET MODEL (Same as training)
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
# METRICS
# ════════════════════════════════════════════════════════════════════════════════════════

class SegmentationMetrics:
    """Calculate segmentation metrics"""
    
    @staticmethod
    def iou_score(predictions, targets, num_classes):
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

# ════════════════════════════════════════════════════════════════════════════════════════
# INFERENCE ENGINE
# ════════════════════════════════════════════════════════════════════════════════════════

class SegmentationInference:
    """Inference engine for segmentation"""
    
    def __init__(self, config):
        self.config = config
        self.device = config.device
        self.model = None
        self.results = []
    
    def load_model(self):
        """Load trained model"""
        print(f"📂 Loading model from {self.config.checkpoint_path}...")

        if not self.config.checkpoint_path.exists():
            raise FileNotFoundError(f"Model not found: {self.config.checkpoint_path}")

        # Load checkpoint first to infer number of output classes (handles checkpoints with different num_classes)
        ckpt = torch.load(self.config.checkpoint_path, map_location='cpu')

        # Heuristic: look for final conv weight key (matches training UNet final Conv2d layer)
        ckpt_num_classes = None
        for k, v in ckpt.items():
            if k.endswith('final.3.weight') and isinstance(v, torch.Tensor) and v.dim() >= 1:
                ckpt_num_classes = v.shape[0]
                break

        if ckpt_num_classes is None:
            # fallback to config value
            ckpt_num_classes = getattr(self.config, 'num_classes', None)

        # Update config and model to use checkpoint's number of classes
        if ckpt_num_classes is not None:
            self.config.num_classes = int(ckpt_num_classes)

        # Build a human-readable disease mapping/colors from the training manifest if available
        try:
            manifest = Path('outputs/manifests/wheat_train.csv')
            if manifest.exists():
                import pandas as pd
                df = pd.read_csv(manifest)
                unique_ids = sorted(df['disease_id'].unique())
                class_map = {0: 'Background'}
                for idx, gid in enumerate(unique_ids, start=1):
                    names = df[df['disease_id'] == gid]['disease_name'].unique()
                    class_map[idx] = names[0] if len(names) > 0 else f'disease_{gid}'

                # assign colors
                base_colors = [
                    (220, 220, 220),  # background
                    (255, 0, 0),
                    (255, 165, 0),
                    (255, 255, 0),
                    (128, 0, 128),
                    (255, 0, 255),
                    (0, 255, 0),
                    (0, 200, 255),
                    (0, 128, 255),
                    (255, 128, 0)
                ]
                colors = {}
                for i in range(self.config.num_classes):
                    colors[i] = base_colors[i % len(base_colors)]

                self.config.disease_mapping = class_map
                self.config.disease_colors = colors
        except Exception:
            # ignore and proceed with default mapping
            pass

        # Create model with correct number of classes and load state
        self.model = UNetResNet50(num_classes=self.config.num_classes, pretrained=False)
        self.model.load_state_dict(ckpt)
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"✅ Model loaded successfully!")
        print(f"   Device: {self.device}")
        print(f"   Classes: {self.config.num_classes}")
    
    def predict(self, image_tensor):
        """Make prediction on single image"""
        with torch.no_grad():
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            logits = self.model(image_tensor)
            predictions = logits.argmax(dim=1).squeeze(0)
            probabilities = F.softmax(logits, dim=1).squeeze(0)
        
        return predictions.cpu(), probabilities.cpu()
    
    def test_dataset(self, test_loader):
        """Test on entire dataset"""
        print("\n" + "=" * 100)
        print("🧪 TESTING ON TEST SET")
        print("=" * 100 + "\n")
        
        all_preds = []
        all_targets = []
        diseases_found = {}
        
        for batch_idx, batch in enumerate(test_loader):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            image_paths = batch['image_path']
            disease_names = batch['disease_name']
            
            with torch.no_grad():
                outputs = self.model(images)
                outputs = F.interpolate(outputs, size=masks.shape[1:], mode='bilinear', align_corners=False)
                preds = outputs.argmax(dim=1)
            
            all_preds.append(preds.cpu())
            all_targets.append(masks.cpu())
            
            # Store results
            for i in range(len(image_paths)):
                disease = disease_names[i]
                if disease not in diseases_found:
                    diseases_found[disease] = 0
                diseases_found[disease] += 1
                
                self.results.append({
                    'image_path': image_paths[i],
                    'disease': disease,
                    'prediction': preds[i].cpu().numpy(),
                    'ground_truth': masks[i].cpu().numpy()
                })
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1}/{len(test_loader)} batches...")
        
        # Calculate metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        mean_iou, ious = SegmentationMetrics.iou_score(all_preds, all_targets, self.config.num_classes)
        
        print("\n" + "-" * 100)
        print(f"📊 OVERALL TEST METRICS")
        print("-" * 100)
        print(f"  Mean IoU: {mean_iou:.4f}")
        print(f"  Total samples: {len(all_preds)}")
        print(f"\n  Per-class IoU:")
        for cls in range(self.config.num_classes):
            disease_name = self.config.disease_mapping[cls]
            iou = ious[cls]
            print(f"    {disease_name:20s}: {iou:.4f}")
        
        print(f"\n  Disease distribution in test set:")
        for disease, count in sorted(diseases_found.items(), key=lambda x: x[1], reverse=True):
            print(f"    {disease:20s}: {count:4d} images")
        
        return mean_iou, ious
    
    def visualize_prediction(self, sample, save_name=None):
        """Visualize single prediction"""
        image = sample['image']
        mask = sample['mask']
        disease_name = sample['disease_name']
        
        # Denormalize image
        image_np = image.permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = (image_np * std + mean).clip(0, 1)
        
        # Get prediction
        pred, prob = self.predict(image)
        pred_np = pred.numpy()
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Wheat Disease Segmentation - {disease_name}', fontsize=16, fontweight='bold')
        
        # Original image
        axes[0, 0].imshow(image_np)
        axes[0, 0].set_title('Original Image', fontweight='bold')
        axes[0, 0].axis('off')
        
        # Ground truth mask
        gt_colored = self._colorize_mask(mask.numpy())
        axes[0, 1].imshow(gt_colored)
        axes[0, 1].set_title('Ground Truth Mask', fontweight='bold')
        axes[0, 1].axis('off')
        
        # Prediction mask
        pred_colored = self._colorize_mask(pred_np)
        axes[0, 2].imshow(pred_colored)
        axes[0, 2].set_title('Predicted Mask', fontweight='bold')
        axes[0, 2].axis('off')
        
        # Overlay on image (ground truth)
        overlay_gt = self._overlay_mask(image_np, mask.numpy(), alpha=0.5)
        axes[1, 0].imshow(overlay_gt)
        axes[1, 0].set_title('Ground Truth Overlay', fontweight='bold')
        axes[1, 0].axis('off')
        
        # Overlay on image (prediction)
        overlay_pred = self._overlay_mask(image_np, pred_np, alpha=0.5)
        axes[1, 1].imshow(overlay_pred)
        axes[1, 1].set_title('Prediction Overlay', fontweight='bold')
        axes[1, 1].axis('off')
        
        # Disease color legend
        ax_legend = axes[1, 2]
        ax_legend.axis('off')
        
        # Create legend
        legend_elements = []
        for cls in range(self.config.num_classes):
            color = np.array(self.config.disease_colors[cls]) / 255.0
            disease_name_map = self.config.disease_mapping[cls]
            legend_elements.append(mpatches.Patch(facecolor=color, label=disease_name_map))
        
        ax_legend.legend(handles=legend_elements, loc='center', fontsize=10, title='Disease Classes')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(save_name, dpi=150, bbox_inches='tight')
            print(f"   Saved: {save_name}")
        
        return fig
    
    def _colorize_mask(self, mask):
        """Convert mask to RGB image"""
        colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for cls in range(self.config.num_classes):
            color = self.config.disease_colors[cls]
            colored[mask == cls] = color
        return colored
    
    def _overlay_mask(self, image, mask, alpha=0.5):
        """Overlay mask on image"""
        mask_colored = self._colorize_mask(mask)
        mask_colored_normalized = mask_colored.astype(np.float32) / 255.0
        overlay = (1 - alpha) * image + alpha * mask_colored_normalized
        return overlay.clip(0, 1)

# ════════════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════════════

def main():
    """Main inference function"""
    # Initialize config
    config = InferenceConfig()
    config.__post_init__()
    
    print("\n" + "=" * 100)
    print("🌾 WHEAT DISEASE SEGMENTATION - INFERENCE")
    print("=" * 100 + "\n")
    
    # Load model
    inference = SegmentationInference(config)
    inference.load_model()
    
    # Load test dataset
    print("\n📂 Loading test dataset...")
    test_dataset = PlantSegmentationDataset(config.test_csv, image_size=config.image_size)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)
    print(f"✅ Test dataset loaded: {len(test_dataset)} samples")
    
    # Test on dataset
    mean_iou, ious = inference.test_dataset(test_loader)
    
    # Visualize sample predictions
    print("\n" + "-" * 100)
    print("📸 GENERATING SAMPLE VISUALIZATIONS")
    print("-" * 100)
    
    # Generate visualizations for 5 random samples
    import random
    random_indices = random.sample(range(len(test_dataset)), min(5, len(test_dataset)))
    
    for idx, sample_idx in enumerate(random_indices):
        sample = test_dataset[sample_idx]
        disease = sample['disease_name']
        save_path = config.viz_dir / f"sample_{sample_idx:04d}_{disease}.png"
        print(f"\n  Generating visualization {idx + 1}/5...")
        inference.visualize_prediction(sample, save_path)
        plt.close()
    
    # Save results summary
    results_summary = {
        'mean_iou': float(mean_iou),
        'per_class_iou': {config.disease_mapping[i]: float(ious[i]) for i in range(config.num_classes)},
        'total_samples': len(test_dataset),
        'model_path': str(config.checkpoint_path)
    }
    
    summary_path = config.output_dir / "inference_results.json"
    with open(summary_path, 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f"\n✅ Results saved to {summary_path}")
    print(f"✅ Visualizations saved to {config.viz_dir}")
    
    print("\n" + "=" * 100)
    print("✨ Inference complete!")
    print("=" * 100 + "\n")

if __name__ == "__main__":
    main()
