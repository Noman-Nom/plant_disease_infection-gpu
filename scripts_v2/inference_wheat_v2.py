#!/usr/bin/env python3
"""
🌾 WHEAT DISEASE SEGMENTATION - CLEAN INFERENCE SCRIPT (V2)

Features:
✓ Uses validated WheatDiseaseDataset (100% correct mapping)
✓ Clean model loading from models_v2/ folder
✓ Per-class IoU calculation
✓ Visualizations saved to models_v2/
✓ Results JSON saved

Author: Plant Segmentation Research
Date: December 2025
"""

import sys
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add datasets_v2 to path
sys.path.insert(0, str(Path(__file__).parent.parent / "datasets_v2"))
from wheat_dataset import WheatDiseaseDataset

# ════════════════════════════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════════════════════════════

class Config:
    model_dir = Path("models_v2")
    checkpoint = model_dir / "checkpoints" / "wheat_best.pth"
    output_viz_dir = model_dir / "visualizations"
    output_results_dir = model_dir / "results"
    
    image_size = 320
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def __post_init__(self):
        self.output_viz_dir.mkdir(parents=True, exist_ok=True)
        self.output_results_dir.mkdir(parents=True, exist_ok=True)

config = Config()
config.__post_init__()

# ════════════════════════════════════════════════════════════════════════════════════════
# U-NET MODEL
# ════════════════════════════════════════════════════════════════════════════════════════

class UNetResNet50(nn.Module):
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
# UTILITIES
# ════════════════════════════════════════════════════════════════════════════════════════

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

def create_visualization(original, ground_truth, prediction, class_names, class_colors, save_path):
    """Create a 2x3 visualization of segmentation results"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    axes[0, 0].imshow(original)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis('off')
    
    # Ground truth mask (colored)
    gt_colored = np.zeros((*ground_truth.shape, 3), dtype=np.uint8)
    for cls_idx, color in class_colors.items():
        gt_colored[ground_truth == cls_idx] = color
    
    axes[0, 1].imshow(gt_colored)
    axes[0, 1].set_title("Ground Truth Mask")
    axes[0, 1].axis('off')
    
    # Prediction mask (colored)
    pred_colored = np.zeros((*prediction.shape, 3), dtype=np.uint8)
    for cls_idx, color in class_colors.items():
        pred_colored[prediction == cls_idx] = color
    
    axes[0, 2].imshow(pred_colored)
    axes[0, 2].set_title("Prediction")
    axes[0, 2].axis('off')
    
    # GT overlay
    overlay_gt = original.copy().astype(float)
    disease_mask_gt = (ground_truth != 0).astype(float)
    overlay_gt = (overlay_gt * (1 - disease_mask_gt[:, :, None] * 0.3) + 
                  (gt_colored.astype(float) * disease_mask_gt[:, :, None] * 0.3))
    axes[1, 0].imshow(overlay_gt.astype(np.uint8))
    axes[1, 0].set_title("GT Overlay")
    axes[1, 0].axis('off')
    
    # Prediction overlay
    overlay_pred = original.copy().astype(float)
    disease_mask_pred = (prediction != 0).astype(float)
    overlay_pred = (overlay_pred * (1 - disease_mask_pred[:, :, None] * 0.3) + 
                    (pred_colored.astype(float) * disease_mask_pred[:, :, None] * 0.3))
    axes[1, 1].imshow(overlay_pred.astype(np.uint8))
    axes[1, 1].set_title("Prediction Overlay")
    axes[1, 1].axis('off')
    
    # Legend
    axes[1, 2].axis('off')
    patches = [mpatches.Patch(color=tuple(c / 255 for c in class_colors[i]), label=class_names[i])
               for i in sorted(class_names.keys())]
    axes[1, 2].legend(handles=patches, loc='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()

# ════════════════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ════════════════════════════════════════════════════════════════════════════════════════

def run_inference():
    logger.info("\n" + "="*80)
    logger.info("🌾 WHEAT DISEASE SEGMENTATION - INFERENCE (V2)")
    logger.info("="*80)
    
    # Load dataset
    logger.info("\n📂 Loading test dataset...")
    test_dataset = WheatDiseaseDataset(
        'outputs/manifests/wheat_test.csv',
        validate=False,
        verbose=True
    )
    
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    num_classes = test_dataset.num_classes
    
    # Load model
    logger.info(f"\n🧠 Loading model from {config.checkpoint}...")
    if not config.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {config.checkpoint}")
    
    model = UNetResNet50(num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(config.checkpoint, map_location=config.device))
    model = model.to(config.device)
    model.eval()
    logger.info(f"✅ Model loaded!")
    
    # Run inference
    logger.info("\n🔍 Running inference on test set...")
    
    all_iou_scores = np.zeros(num_classes)
    per_image_metrics = []
    sample_viz_count = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            images = batch['image'].to(config.device)
            masks = batch['mask'].to(config.device)
            disease_names = batch['disease_name']
            image_paths = batch['image_path']
            
            # Predict
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            
            # Calculate IoU
            iou_scores = calculate_iou(predictions, masks, num_classes)
            all_iou_scores += iou_scores
            
            per_image_metrics.append({
                'image_path': image_paths[0],
                'disease_name': disease_names[0],
                'iou_scores': iou_scores.tolist()
            })
            
            # Save visualization for first 5 samples
            if sample_viz_count < 5:
                # Load original image
                img_path = Path(image_paths[0])
                original = np.array(Image.open(img_path).convert('RGB').resize((320, 320)))
                
                gt = masks[0].cpu().numpy()
                pred = predictions[0].cpu().numpy()
                
                # Create color mapping
                base_colors = [
                    (220, 220, 220),  # bg
                    (255, 0, 0),
                    (255, 165, 0),
                    (255, 255, 0),
                    (128, 0, 128),
                    (255, 0, 255),
                    (0, 255, 0),
                    (0, 200, 255),
                    (0, 128, 255),
                ]
                
                class_colors = {i: base_colors[i % len(base_colors)] for i in range(num_classes)}
                
                save_path = config.output_viz_dir / f"sample_{batch_idx:04d}_{disease_names[0]}.png"
                create_visualization(original, gt, pred, test_dataset.class_names, class_colors, save_path)
                logger.info(f"   Saved visualization: {save_path}")
                
                sample_viz_count += 1
            
            if (batch_idx + 1) % 50 == 0:
                logger.info(f"   Processed {batch_idx + 1}/{len(test_loader)} images...")
    
    # Calculate final metrics
    mean_iou_per_class = all_iou_scores / len(test_loader)
    mean_iou_overall = mean_iou_per_class.mean()
    
    # Log results
    logger.info("\n" + "="*80)
    logger.info("📊 TEST RESULTS")
    logger.info("="*80)
    
    logger.info(f"\nMean IoU (Overall): {mean_iou_overall:.4f}")
    logger.info("\nPer-Class IoU:")
    for cls_idx, iou in enumerate(mean_iou_per_class):
        class_name = test_dataset.class_names.get(cls_idx, f"Class_{cls_idx}")
        logger.info(f"  {cls_idx} - {class_name:40s}: {iou:.4f}")
    
    # Save results
    results = {
        'mean_iou_overall': float(mean_iou_overall),
        'mean_iou_per_class': mean_iou_per_class.tolist(),
        'class_names': test_dataset.class_names,
        'num_samples': len(test_loader),
        'num_classes': num_classes,
        'per_image_metrics': per_image_metrics
    }
    
    results_path = config.output_results_dir / "inference_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n💾 Results saved to {results_path}")
    logger.info(f"💾 Visualizations saved to {config.output_viz_dir}")
    logger.info("\n✅ Inference complete!")

if __name__ == "__main__":
    torch.backends.cudnn.enabled = False
    run_inference()
