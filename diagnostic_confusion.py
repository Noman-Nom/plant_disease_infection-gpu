#!/usr/bin/env python
"""
Diagnostic: Compute per-class confusion matrix and pixel-level metrics
to understand why the model is failing to detect diseases.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from torchvision import models
from collections import defaultdict

# Define UNetResNet50
class UNetResNet50(nn.Module):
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

print("=" * 90)
print("DIAGNOSTIC: PER-CLASS CONFUSION MATRIX & PIXEL-LEVEL METRICS")
print("=" * 90)

# Load model
print("\n📂 Loading focal loss model...")
ckpt = torch.load('outputs/models/checkpoints/wheat_best_focal.pth', map_location='cuda')
model = UNetResNet50(num_classes=9, pretrained=False)
model.load_state_dict(ckpt)
model = model.to('cuda')
model.eval()
print("✅ Model loaded.")

# Load manifest and build mappings
df = pd.read_csv('outputs/manifests/wheat_test.csv')
unique_ids = sorted(df['disease_id'].unique())
id2class = {int(gid): (idx + 1) for idx, gid in enumerate(unique_ids)}

class_names = {0: "Background"}
for idx, gid in enumerate(unique_ids, start=1):
    names = df[df['disease_id'] == gid]['disease_name'].unique()
    class_names[idx] = names[0] if len(names) > 0 else f'disease_{gid}'

print(f"\n✓ Loaded {len(df)} test images")
print(f"✓ Class mapping: {class_names}")

# Initialize confusion matrix
num_classes = 9
confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
per_class_gt_pixels = np.zeros(num_classes, dtype=np.int64)
per_class_pred_pixels = np.zeros(num_classes, dtype=np.int64)

print("\n📊 Processing test set...")
print("-" * 90)

# Sample a subset of test images for speed (but process all if small)
sample_size = min(100, len(df))
sample_indices = np.random.choice(len(df), size=sample_size, replace=False)

for sample_idx, idx in enumerate(sample_indices):
    row = df.iloc[idx]
    img_path = Path(row['image_path'])
    mask_path = Path(row['mask_path'])
    
    if not img_path.exists() or not mask_path.exists():
        continue
    
    # Load and process image
    img = Image.open(img_path).convert('RGB')
    img_resized = img.resize((320, 320), Image.BILINEAR)
    img_np = np.array(img_resized, dtype=np.float32) / 255.0
    
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_np = (img_np - mean) / std
    
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float().unsqueeze(0).to('cuda')
    
    # Predict
    with torch.no_grad():
        logits = model(img_tensor)
        preds = logits.argmax(dim=1).squeeze(0).cpu().numpy()
    
    # Load and remap ground truth mask
    mask = Image.open(mask_path).convert('L')
    mask_resized = mask.resize((320, 320), Image.NEAREST)
    mask_np = np.array(mask_resized, dtype=np.int64)
    
    remapped = np.zeros_like(mask_np, dtype=np.int64)
    for gid, loc in id2class.items():
        remapped[mask_np == int(gid)] = int(loc)
    
    # Flatten and accumulate
    preds_flat = preds.flatten()
    remapped_flat = remapped.flatten()
    
    # Build confusion matrix
    for true_class in range(num_classes):
        for pred_class in range(num_classes):
            match = ((remapped_flat == true_class) & (preds_flat == pred_class)).sum()
            confusion_matrix[true_class, pred_class] += match
    
    # Count per-class pixels
    for c in range(num_classes):
        per_class_gt_pixels[c] += (remapped_flat == c).sum()
        per_class_pred_pixels[c] += (preds_flat == c).sum()
    
    if (sample_idx + 1) % 20 == 0:
        print(f"  Processed {sample_idx + 1}/{len(sample_indices)} images...")

print(f"\n✅ Processing complete ({len(sample_indices)} images analyzed)")

# Print per-class ground truth vs predicted pixel counts
print("\n" + "=" * 90)
print("PER-CLASS PIXEL DISTRIBUTION")
print("=" * 90)
print(f"{'Class':3s} {'Disease Name':40s} {'GT Pixels':>12s} {'Pred Pixels':>12s} {'GT %':>8s} {'Pred %':>8s}")
print("-" * 90)

total_gt_pixels = per_class_gt_pixels.sum()
total_pred_pixels = per_class_pred_pixels.sum()

for c in range(num_classes):
    name = class_names.get(c, f"class_{c}")
    gt_pct = (per_class_gt_pixels[c] / total_gt_pixels * 100) if total_gt_pixels > 0 else 0
    pred_pct = (per_class_pred_pixels[c] / total_pred_pixels * 100) if total_pred_pixels > 0 else 0
    print(f"{c:<3d} {name:<40s} {per_class_gt_pixels[c]:>12d} {per_class_pred_pixels[c]:>12d} {gt_pct:>7.2f}% {pred_pct:>7.2f}%")

# Print confusion matrix (normalized by row: what % did the model predict for each GT class)
print("\n" + "=" * 90)
print("CONFUSION MATRIX (Rows=Ground Truth, Columns=Predictions, Normalized by Row)")
print("=" * 90)
gt_pred_label = "GT \\ Pred"
print(f"{gt_pred_label:15s}", end="")
for c in range(num_classes):
    print(f"{c:>8d}", end="")
print()
print("-" * 90)

for gt_class in range(num_classes):
    total = confusion_matrix[gt_class].sum()
    if total == 0:
        continue
    
    name = class_names.get(gt_class, f"class_{gt_class}")
    print(f"{name[:15]:15s}", end="")
    
    for pred_class in range(num_classes):
        pct = (confusion_matrix[gt_class, pred_class] / total * 100) if total > 0 else 0
        print(f"{pct:>7.1f}%", end=" ")
    print()

# Per-class precision, recall, F1
print("\n" + "=" * 90)
print("PER-CLASS PRECISION, RECALL, F1-SCORE")
print("=" * 90)
print(f"{'Class':3s} {'Disease Name':40s} {'Precision':>12s} {'Recall':>12s} {'F1-Score':>12s}")
print("-" * 90)

for c in range(num_classes):
    name = class_names.get(c, f"class_{c}")
    
    # TP: confusion_matrix[c, c]
    # FP: sum of column c minus TP
    # FN: sum of row c minus TP
    tp = confusion_matrix[c, c]
    fp = confusion_matrix[:, c].sum() - tp
    fn = confusion_matrix[c, :].sum() - tp
    
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
    
    print(f"{c:<3d} {name:<40s} {precision:>12.4f} {recall:>12.4f} {f1:>12.4f}")

print("\n" + "=" * 90)
print("INTERPRETATION")
print("=" * 90)

# Find most common GT class
if total_gt_pixels > 0:
    most_common_gt_class = np.argmax(per_class_gt_pixels)
    most_common_gt_pct = per_class_gt_pixels[most_common_gt_class] / total_gt_pixels * 100
    print(f"\n🎯 Most common GT class: {class_names[most_common_gt_class]} ({most_common_gt_pct:.2f}% of GT pixels)")

# Find what the model predicts most
if total_pred_pixels > 0:
    most_common_pred_class = np.argmax(per_class_pred_pixels)
    most_common_pred_pct = per_class_pred_pixels[most_common_pred_class] / total_pred_pixels * 100
    print(f"🎯 Most common predicted class: {class_names[most_common_pred_class]} ({most_common_pred_pct:.2f}% of predictions)")

# Diagnosis: how many disease pixels are correctly detected?
disease_gt_pixels = per_class_gt_pixels[1:].sum()  # All disease classes (1-8)
disease_pred_pixels = per_class_pred_pixels[1:].sum()
disease_tp = sum(confusion_matrix[c, c] for c in range(1, num_classes))  # Correct predictions for disease classes

print(f"\n📊 Disease pixel statistics:")
print(f"   Total GT disease pixels: {disease_gt_pixels}")
print(f"   Total predicted disease pixels: {disease_pred_pixels}")
print(f"   Correctly predicted disease pixels (TP): {disease_tp}")
print(f"   Disease recall: {disease_tp / disease_gt_pixels * 100:.2f}% (of GT disease pixels correctly detected)")
print(f"   Model's disease prediction rate: {disease_pred_pixels / total_pred_pixels * 100:.2f}% of all predictions")

if disease_pred_pixels < disease_gt_pixels * 0.1:
    print(f"\n❌ DIAGNOSIS: Model is severely underpredicting disease pixels.")
    print(f"   It predicts <10% of disease pixels as disease classes.")
    print(f"   Most disease pixels are being classified as: ", end="")
    
    # Find where disease GT pixels are being misclassified
    for gt_class in range(1, num_classes):
        # Where are GT disease pixels going in predictions?
        misclass = confusion_matrix[gt_class, 0]  # How many disease pixels -> background?
        if misclass > 0:
            pct = misclass / confusion_matrix[gt_class].sum() * 100
            print(f"{pct:.1f}% -> {class_names[0]}", end=" ")
    print()
elif disease_tp / disease_gt_pixels > 0.5:
    print(f"\n✅ DIAGNOSIS: Model is detecting disease pixels reasonably well!")
else:
    print(f"\n⚠️  DIAGNOSIS: Model detects some disease pixels but not enough.")
    print(f"   {disease_tp / disease_gt_pixels * 100:.1f}% recall suggests underfitting or underweighting.")

print("\n" + "=" * 90)
